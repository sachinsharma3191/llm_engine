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
export const MODELS_PATH = "/api/models";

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

export async function generate(
  params: GenerationParams,
  options: { signal?: AbortSignal; onEvent: (event: StreamEvent) => void; url?: string },
): Promise<void> {
  const response = await fetch(options.url ?? COMPLETIONS_PATH, {
    method: "POST",
    headers: { "content-type": "application/json", accept: "text/event-stream" },
    body: JSON.stringify({ ...params, stream: true }),
    signal: options.signal,
  });
  if (!response.ok) throw await readError(response);
  if (!response.body) throw new ApiClientError(response.status, "empty_response", "the server sent no body");
  for await (const event of streamEvents(response.body)) {
    options.onEvent(event);
    if (event.type === "error" || event.type === "done") return;
  }
}

export async function listModels(url: string = MODELS_PATH): Promise<string[]> {
  const response = await fetch(url);
  if (!response.ok) throw await readError(response);
  const body = (await response.json()) as { data?: Array<{ id: string }> };
  return (body.data ?? []).map((model) => model.id);
}
