/**
 * Incremental Server-Sent Events parser.
 *
 * Follows the WHATWG event-stream rules that matter here: lines end with LF,
 * CRLF or a bare CR; a blank line dispatches the event; a `data:` value strips
 * one leading space; multiple data lines join with LF; lines starting with a
 * colon are comments. A trailing CR is held until the next character shows
 * whether it is a CRLF pair, so a frame split at any byte parses the same.
 */

export interface SseEvent {
  event: string;
  data: string;
}

export class SseParser {
  private buffer = "";
  private dataLines: string[] = [];
  private eventName = "";

  feed(chunk: string): SseEvent[] {
    this.buffer += chunk;
    const events: SseEvent[] = [];
    for (;;) {
      const match = /\r\n|\n|\r/.exec(this.buffer);
      if (!match) break;
      // A CR at the very end could be the first half of CRLF; wait for more input.
      if (match[0] === "\r" && match.index === this.buffer.length - 1) break;
      const line = this.buffer.slice(0, match.index);
      this.buffer = this.buffer.slice(match.index + match[0].length);
      const event = this.processLine(line);
      if (event) events.push(event);
    }
    return events;
  }

  /** Call at end of stream. Dispatches a final event only if it was terminated by a blank line. */
  flush(): SseEvent[] {
    const events: SseEvent[] = [];
    if (this.buffer.length > 0) {
      const line = this.buffer.replace(/\r$/, "");
      this.buffer = "";
      const event = this.processLine(line);
      if (event) events.push(event);
    }
    return events;
  }

  private processLine(line: string): SseEvent | null {
    if (line === "") {
      if (this.dataLines.length === 0) {
        this.eventName = "";
        return null;
      }
      const event = {
        event: this.eventName || "message",
        data: this.dataLines.join("\n"),
      };
      this.dataLines = [];
      this.eventName = "";
      return event;
    }
    if (line.startsWith(":")) return null;
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "data") this.dataLines.push(value);
    else if (field === "event") this.eventName = value;
    return null;
  }
}

/** Parse a whole SSE document in one call. Used by tests and simple fixtures. */
export function parseSse(text: string): SseEvent[] {
  const parser = new SseParser();
  return [...parser.feed(text), ...parser.flush()];
}
