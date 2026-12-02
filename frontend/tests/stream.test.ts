// @vitest-environment node
import { describe, expect, it } from "vitest";
import { mapSseEvent, StreamProtocolError } from "@/lib/stream";

describe("mapSseEvent", () => {
  it("maps a token chunk and a finishing chunk", () => {
    expect(mapSseEvent({ event: "message", data: '{"choices":[{"text":"hi","finish_reason":null}]}' })).toEqual([
      { type: "token", text: "hi" },
    ]);
    expect(mapSseEvent({ event: "message", data: '{"choices":[{"text":"","finish_reason":"length"}]}' })).toEqual([
      { type: "finish", reason: "length" },
    ]);
  });

  it("emits the tail text before the finish reason in one chunk", () => {
    expect(mapSseEvent({ event: "message", data: '{"choices":[{"text":"end","finish_reason":"stop"}]}' })).toEqual([
      { type: "token", text: "end" },
      { type: "finish", reason: "stop" },
    ]);
  });

  it("maps [DONE] and error events", () => {
    expect(mapSseEvent({ event: "message", data: "[DONE]" })).toEqual([{ type: "done" }]);
    expect(mapSseEvent({ event: "error", data: '{"type":"engine_error","message":"no room"}' })).toEqual([
      { type: "error", message: "no room" },
    ]);
    expect(mapSseEvent({ event: "error", data: "not json" })).toEqual([
      { type: "error", message: "generation failed" },
    ]);
  });

  it("rejects malformed frames rather than guessing", () => {
    expect(() => mapSseEvent({ event: "message", data: "{oops" })).toThrow(StreamProtocolError);
    expect(() => mapSseEvent({ event: "message", data: '{"choices":[]}' })).toThrow(StreamProtocolError);
  });

  it("keeps Unicode text intact", () => {
    const [event] = mapSseEvent({ event: "message", data: JSON.stringify({ choices: [{ text: "世界🙂" }] }) });
    expect(event).toEqual({ type: "token", text: "世界🙂" });
  });

  it("reads chat deltas as token text", () => {
    expect(mapSseEvent({ event: "message", data: '{"choices":[{"delta":{"content":"Hi"},"finish_reason":null}]}' })).toEqual([
      { type: "token", text: "Hi" },
    ]);
    expect(mapSseEvent({ event: "message", data: '{"choices":[{"delta":{},"finish_reason":"stop"}]}' })).toEqual([
      { type: "finish", reason: "stop" },
    ]);
  });
});
