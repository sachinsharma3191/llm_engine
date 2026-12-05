/**
 * Browser client for the streaming completion route.
 *
 * Talks to same-origin route handlers, which hold the backend URL and any API
 * key on the server. Every error the engine returns uses one shape,
 * {"error": {"type", "message"}}, and is surfaced as ApiClientError.
 */

import { type StreamEvent, mapSseEvent } from "./stream";
import { SseParser } from "./sse";

export interface GenerationParams {
  prompt: string;
  /** Full conversation for chat models. When given, it is sent instead of the prompt alone. */
  messages?: Array<{ role: "system" | "user" | "assistant"; content: string }>;
  /** Text the reply already has. Chat only: the model continues it from where it stopped. */
  continue_text?: string;
  /** Identifies the chat session. Chat only: lets chatEnd stop this chat and no other. */
  chatId?: string;
  model?: string;
  max_tokens: number;
  temperature: number;
  top_p: number;
  top_k: number;
  seed?: number;
}

export class ApiClientError extends Error {
  constructor(
    readonly status: number,
    readonly kind: string,
    message: string,
  ) {
    super(message);
  }
}

export const COMPLETIONS_PATH = "/api/completions";
export const CHAT_PATH = "/api/chat";
export const MODELS_PATH = "/api/models";
export const CHAT_END_PATH = "/api/chat/end";

export interface ModelInfo {
  id: string;
  chatTemplate: boolean;
}

async function readError(response: Response): Promise<ApiClientError> {
  let kind = "http_error";
  let message = `request failed with status ${response.status}`;
  try {
    const body = (await response.json()) as { error?: { type?: string; message?: string } };
    if (body.error?.type) kind = body.error.type;
    if (body.error?.message) message = body.error.message;
  } catch {
    // Non-JSON error bodies keep the generic message.
  }
  return new ApiClientError(response.status, kind, message);
}

/** Decode a streaming body to typed events. Multi-byte characters split across chunks decode correctly. */
export async function* streamEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<StreamEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder("utf-8");
  const parser = new SseParser();
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      for (const sse of parser.feed(decoder.decode(value, { stream: true }))) {
        for (const event of mapSseEvent(sse)) yield event;
      }
    }
    for (const sse of parser.feed(decoder.decode())) {
      for (const event of mapSseEvent(sse)) yield event;
    }
    for (const sse of parser.flush()) {
      for (const event of mapSseEvent(sse)) yield event;
    }
  } finally {
    // An early return (error, done, or abandoned) must not leave the body open.
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

/** Build the request body for the endpoint: chat takes messages, completions takes a prompt. */
export function requestBody(params: GenerationParams, chat: boolean): Record<string, unknown> {
  const { prompt, messages, chatId, ...rest } = params;
  const common = { ...rest, stream: true };
  if (!chat) return { ...common, prompt };
  return {
    ...common,
    messages: messages ?? [{ role: "user", content: prompt }],
    ...(chatId !== undefined ? { chat_id: chatId } : {}),
  };
}

/**
 * Asks the engine to stop one chat's requests. Best effort: the browser has already
 * closed its own stream, so a failure here only means the engine finishes on its own.
 * Resolves to the number of requests the engine cancelled.
 */
export async function endChat(chatId: string, url: string = CHAT_END_PATH): Promise<number> {
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ chat_id: chatId }),
    });
    if (!response.ok) return 0;
    const body = (await response.json()) as { cancelled?: number };
    return typeof body.cancelled === "number" ? body.cancelled : 0;
  } catch {
    return 0;
  }
}

/** Longest silence we accept from a stream before giving up. The engine itself stops after 60 s. */
export const STALL_MS = 90_000;

export async function generate(
  params: GenerationParams,
  options: {
    signal?: AbortSignal;
    onEvent: (event: StreamEvent) => void;
    url?: string;
    chat?: boolean;
    stallMs?: number;
  },
): Promise<void> {
  const url = options.url ?? (options.chat ? CHAT_PATH : COMPLETIONS_PATH);
  const stallMs = options.stallMs ?? STALL_MS;

  // The watchdog aborts the request when no event arrives for stallMs. A user
  // cancel reaches the same controller, so both paths close the connection and
  // the engine frees the request's memory.
  const local = new AbortController();
  let stalled = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const arm = () => {
    if (timer !== undefined) clearTimeout(timer);
    timer = setTimeout(() => {
      stalled = true;
      local.abort();
    }, stallMs);
  };
  const forward = () => local.abort();
  options.signal?.addEventListener("abort", forward);
  if (options.signal?.aborted) local.abort();

  arm();
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json", accept: "text/event-stream" },
      body: JSON.stringify(requestBody(params, options.chat === true)),
      signal: local.signal,
    });
    if (!response.ok) throw await readError(response);
    if (!response.body) throw new ApiClientError(response.status, "empty_response", "the server sent no body");
    for await (const event of streamEvents(response.body)) {
      arm();
      options.onEvent(event);
      if (event.type === "error" || event.type === "done") return;
    }
  } catch (error) {
    if (stalled) {
      throw new ApiClientError(
        504,
        "timeout",
        `no output for ${Math.round(stallMs / 1000)} seconds; the engine may be stuck. Try again or cancel.`,
      );
    }
    throw error;
  } finally {
    if (timer !== undefined) clearTimeout(timer);
    options.signal?.removeEventListener("abort", forward);
  }
}

export async function listModels(url: string = MODELS_PATH): Promise<ModelInfo[]> {
  const response = await fetch(url);
  if (!response.ok) throw await readError(response);
  const body = (await response.json()) as {
    data?: Array<{ id: string; chat?: boolean; chat_template?: boolean }>;
  };
  // ``chat`` is the catalog's tuning; fall back to the template only for models it does not list.
  return (body.data ?? []).map((model) => ({
    id: model.id,
    chatTemplate: model.chat ?? model.chat_template === true,
  }));
}
