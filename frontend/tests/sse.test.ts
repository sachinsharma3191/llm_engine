// @vitest-environment node
import { describe, expect, it } from "vitest";
import { parseSse, SseParser } from "@/lib/sse";

const SAMPLE =
  'data: {"choices":[{"text":"hel"}]}\n\n' +
  'data: {"choices":[{"text":"lo"}]}\n\n' +
  "event: error\ndata: {\"message\":\"boom\"}\n\n" +
  "data: [DONE]\n\n";

describe("SseParser", () => {
  it("parses whole frames", () => {
    const events = parseSse(SAMPLE);
    expect(events.map((e) => e.event)).toEqual(["message", "message", "error", "message"]);
    expect(events[3].data).toBe("[DONE]");
  });

  it("gives the same events however the bytes are split", () => {
    const expected = parseSse(SAMPLE);
    for (let cut = 0; cut <= SAMPLE.length; cut++) {
      const parser = new SseParser();
      const events = [...parser.feed(SAMPLE.slice(0, cut)), ...parser.feed(SAMPLE.slice(cut)), ...parser.flush()];
      expect(events).toEqual(expected);
    }
  });

  it("handles CRLF and bare CR line endings", () => {
    const crlf = parseSse('data: one\r\n\r\ndata: two\r\n\r\n');
    const cr = parseSse("data: one\r\rdata: two\r\r");
    expect(crlf.map((e) => e.data)).toEqual(["one", "two"]);
    expect(cr.map((e) => e.data)).toEqual(["one", "two"]);
  });

  it("holds a trailing CR until the next byte decides CRLF", () => {
    const parser = new SseParser();
    expect(parser.feed("data: a\r")).toEqual([]);
    expect(parser.feed("\ndata: b\r\n\r\n")).toEqual([{ event: "message", data: "a\nb" }]);
  });

  it("joins multi-line data with LF and ignores comments", () => {
    const events = parseSse(": keep-alive\ndata: first\ndata: second\n\n");
    expect(events).toEqual([{ event: "message", data: "first\nsecond" }]);
  });

  it("strips exactly one leading space from a value", () => {
    expect(parseSse("data:  two-spaces\n\n")[0].data).toBe(" two-spaces");
    expect(parseSse("data:nospace\n\n")[0].data).toBe("nospace");
  });

  it("dispatches nothing for a blank line without data", () => {
    expect(parseSse("\n\n\n")).toEqual([]);
  });

  it("flush emits a final event that lacked its blank line only when it has data", () => {
    const parser = new SseParser();
    parser.feed("data: tail\n");
    expect(parser.flush()).toEqual([]);
    const complete = new SseParser();
    complete.feed("data: tail\n\n");
    expect(complete.flush()).toEqual([]);
  });
});
