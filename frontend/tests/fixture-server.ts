/**
 * A controlled stand-in for the engine's completion endpoint. It writes SSE in
 * deliberately awkward pieces, so the client sees frames split mid-line and
 * multi-byte characters split mid-codepoint.
 */
import http from "node:http";
import type { AddressInfo } from "node:net";

export interface Fixture {
  url: string;
  close(): Promise<void>;
  lastBody: () => unknown;
  lastHeaders: () => Record<string, string | string[] | undefined>;
  disconnects: () => number;
}

export interface FixtureOptions {
  tokens?: string[];
  pieceBytes?: number;
  status?: number;
  errorBody?: unknown;
  delayMs?: number;
}

export async function startFixture(options: FixtureOptions = {}): Promise<Fixture> {
  let lastBody: unknown = null;
  let lastHeaders: Record<string, string | string[] | undefined> = {};
  let disconnects = 0;
  const tokens = options.tokens ?? ["héllo", " 世界", " 🙂"];
  const pieceBytes = options.pieceBytes ?? 3;

  const server = http.createServer((request, response) => {
    if (request.method === "GET" && request.url === "/v1/models") {
      response.writeHead(200, { "content-type": "application/json" });
      response.end(JSON.stringify({ object: "list", data: [{ id: "fixture/model" }] }));
      return;
    }
    if (request.method !== "POST" || request.url !== "/v1/completions") {
      response.writeHead(404).end();
      return;
    }
    let raw = "";
    request.on("data", (chunk) => (raw += chunk));
    request.on("end", async () => {
      lastBody = JSON.parse(raw);
      lastHeaders = request.headers;
      if (options.status && options.status !== 200) {
        response.writeHead(options.status, { "content-type": "application/json" });
        response.end(JSON.stringify(options.errorBody ?? { error: { type: "invalid_request", message: "bad" } }));
        return;
      }
      response.writeHead(200, { "content-type": "text/event-stream" });
      response.on("close", () => {
        if (!response.writableEnded) disconnects += 1;
      });
      const frames = [
        ...tokens.map((text) => `data: ${JSON.stringify({ choices: [{ text, finish_reason: null }] })}\n\n`),
        `data: ${JSON.stringify({ choices: [{ text: "", finish_reason: "length" }] })}\n\n`,
        "data: [DONE]\n\n",
      ];
      const wire = Buffer.from(frames.join(""), "utf8");
      for (let offset = 0; offset < wire.length; offset += pieceBytes) {
        if (response.destroyed) return;
        response.write(wire.subarray(offset, offset + pieceBytes));
        if (options.delayMs) await new Promise((resolve) => setTimeout(resolve, options.delayMs));
      }
      response.end();
    });
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}`,
    close: () => new Promise((resolve) => server.close(() => resolve())),
    lastBody: () => lastBody,
    lastHeaders: () => lastHeaders,
    disconnects: () => disconnects,
  };
}
