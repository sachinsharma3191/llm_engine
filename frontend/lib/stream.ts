/**
 * Maps raw SSE events from the engine's completion stream to typed client events.
 *
 * Contract (see serving/app.py): each data frame is a JSON chunk with
 * `choices[0].text` and `finish_reason`. A final chunk carries a non-null
 * finish_reason, then `data: [DONE]`. Errors arrive as `event: error`.
 */

import type { SseEvent } from "./sse";

export type StreamEvent =
  | { type: "token"; text: string }
  | { type: "finish"; reason: string }
  | { type: "error"; message: string }
  | { type: "done" };

export class StreamProtocolError extends Error {}

interface CompletionChunk {
  choices?: Array<{
    text?: string;
    delta?: { content?: string };
    finish_reason?: string | null;
  }>;
}

export function mapSseEvent(event: SseEvent): StreamEvent[] {
  if (event.event === "error") {
    let message = "generation failed";
    try {
      const parsed = JSON.parse(event.data) as { message?: unknown };
      if (typeof parsed.message === "string") message = parsed.message;
    } catch {
      // Keep the generic message; the stream is already failing.
    }
    return [{ type: "error", message }];
  }
  if (event.data === "[DONE]") return [{ type: "done" }];

  let chunk: CompletionChunk;
  try {
    chunk = JSON.parse(event.data) as CompletionChunk;
  } catch (error) {
    throw new StreamProtocolError(`malformed stream frame: ${(error as Error).message}`);
  }
  const choice = chunk.choices?.[0];
  if (!choice) throw new StreamProtocolError("stream frame has no choice");

  const out: StreamEvent[] = [];
  // Completions stream `text`; chat streams `delta.content`.
  const text = choice.text ?? choice.delta?.content ?? "";
  if (text) out.push({ type: "token", text });
  if (choice.finish_reason) out.push({ type: "finish", reason: choice.finish_reason });
  return out;
}
