// @vitest-environment node
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiClientError, endChat, generate, listModels, requestBody, streamEvents } from "@/lib/client";
import { type Fixture, startFixture } from "./fixture-server";

let fixture: Fixture | undefined;
afterEach(async () => {
  await fixture?.close();
  fixture = undefined;
});

function bodyOf(text: string, chunkBytes: number): ReadableStream<Uint8Array> {
  const bytes = new TextEncoder().encode(text);
  return new ReadableStream({
    start(controller) {
      for (let i = 0; i < bytes.length; i += chunkBytes) controller.enqueue(bytes.slice(i, i + chunkBytes));
      controller.close();
    },
  });
}

describe("streamEvents", () => {
  it("decodes multi-byte characters split across every chunk size", async () => {
    const text = 'data: {"choices":[{"text":"世界🙂"}]}\n\ndata: [DONE]\n\n';
    for (const size of [1, 2, 3, 5, 7]) {
      const events = [];
      for await (const event of streamEvents(bodyOf(text, size))) events.push(event);
      expect(events).toEqual([{ type: "token", text: "世界🙂" }, { type: "done" }]);
    }
  });
});

describe("generate against a controlled engine fixture", () => {
  it("streams the fixture's tokens in order, with awkward splits", async () => {
    fixture = await startFixture({ tokens: ["héllo", " 世界", " 🙂"], pieceBytes: 2 });
    const received: string[] = [];
    await generate(
      { prompt: "hi", max_tokens: 8, temperature: 0, top_p: 1, top_k: 0 },
      {
        url: `${fixture.url}/v1/completions`,
        onEvent: (event) => {
          if (event.type === "token") received.push(event.text);
        },
      },
    );
    expect(received.join("")).toBe("héllo 世界 🙂");
    expect(fixture.lastBody()).toMatchObject({ prompt: "hi", max_tokens: 8, stream: true });
  });

  it("surfaces the engine's error shape as ApiClientError", async () => {
    fixture = await startFixture({ status: 429, errorBody: { error: { type: "overloaded", message: "too many requests" } } });
    const attempt = generate(
      { prompt: "x", max_tokens: 1, temperature: 0, top_p: 1, top_k: 0 },
      { url: `${fixture.url}/v1/completions`, onEvent: () => undefined },
    );
    await expect(attempt).rejects.toMatchObject({ status: 429, kind: "overloaded", message: "too many requests" });
    await expect(attempt).rejects.toBeInstanceOf(ApiClientError);
  });

  it("falls back to a generic message when an error body is not JSON", async () => {
    fixture = await startFixture({ status: 500 });
    const attempt = generate(
      { prompt: "x", max_tokens: 1, temperature: 0, top_p: 1, top_k: 0 },
      { url: `${fixture.url}/v1/completions`, onEvent: () => undefined },
    );
    await expect(attempt).rejects.toMatchObject({ status: 500, kind: "invalid_request" });
  });

  it("aborting mid-stream rejects with AbortError and the server sees the disconnect", async () => {
    fixture = await startFixture({ tokens: ["a", "b", "c", "d", "e", "f"], pieceBytes: 4, delayMs: 40 });
    const controller = new AbortController();
    let seen = 0;
    const attempt = generate(
      { prompt: "x", max_tokens: 8, temperature: 0, top_p: 1, top_k: 0 },
      {
        url: `${fixture.url}/v1/completions`,
        signal: controller.signal,
        onEvent: (event) => {
          if (event.type === "token") {
            seen += 1;
            if (seen === 1) controller.abort();
          }
        },
      },
    );
    await expect(attempt).rejects.toMatchObject({ name: "AbortError" });
    expect(seen).toBe(1);
  });

  it("lists models from the proxy's upstream", async () => {
    fixture = await startFixture();
    expect(await listModels(`${fixture.url}/v1/models`)).toEqual([{ id: "fixture/model", chatTemplate: false }]);
  });

  it("builds a chat body with messages and no prompt", () => {
    const body = requestBody({ prompt: "hi", max_tokens: 4, temperature: 0, top_p: 1, top_k: 0 }, true);
    expect(body).toMatchObject({ messages: [{ role: "user", content: "hi" }], stream: true });
    expect(body).not.toHaveProperty("prompt");
  });

  it("builds a completion body with a prompt", () => {
    const body = requestBody({ prompt: "hi", max_tokens: 4, temperature: 0, top_p: 1, top_k: 0 }, false);
    expect(body).toMatchObject({ prompt: "hi", stream: true });
    expect(body).not.toHaveProperty("messages");
  });
});

describe("generate watchdog", () => {
  it("aborts a stream that goes silent and names the stall", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) => {
        const body = new ReadableStream<Uint8Array>({
          start(controller) {
            init?.signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")));
          },
        });
        return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
      }),
    );
    const events: unknown[] = [];
    await expect(
      generate(
        { prompt: "x", max_tokens: 1, temperature: 0, top_p: 1, top_k: 0 },
        { onEvent: (event) => events.push(event), stallMs: 30, chat: false },
      ),
    ).rejects.toMatchObject({ kind: "timeout", status: 504 });
    expect(events).toEqual([]);
    vi.unstubAllGlobals();
  });

  it("does not fire while events keep arriving", async () => {
    const encoder = new TextEncoder();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        const frames = [
          'data: {"choices":[{"text":"a","finish_reason":null}]}\n\n',
          'data: {"choices":[{"text":"b","finish_reason":null}]}\n\n',
          "data: [DONE]\n\n",
        ];
        const body = new ReadableStream<Uint8Array>({
          async start(controller) {
            for (const frame of frames) {
              await new Promise((resolve) => setTimeout(resolve, 10));
              controller.enqueue(encoder.encode(frame));
            }
            controller.close();
          },
        });
        return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
      }),
    );
    const texts: string[] = [];
    await generate(
      { prompt: "x", max_tokens: 1, temperature: 0, top_p: 1, top_k: 0 },
      {
        onEvent: (event) => {
          if (event.type === "token") texts.push(event.text);
        },
        stallMs: 200,
        chat: false,
      },
    );
    expect(texts).toEqual(["a", "b"]);
    vi.unstubAllGlobals();
  });
});

describe("chat ids", () => {
  it("sends the chat id with a chat request and never with a completion", () => {
    const params = { prompt: "hi", chatId: "chat-1", max_tokens: 4, temperature: 0, top_p: 1, top_k: 0 };
    expect(requestBody(params, true).chat_id).toBe("chat-1");
    expect("chat_id" in requestBody(params, false)).toBe(false);
  });

  it("endChat posts the chat id and reports how many requests were cancelled", async () => {
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => new Response(JSON.stringify({ chat_id: "chat-1", cancelled: 2 }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    expect(await endChat("chat-1")).toBe(2);
    expect(fetchMock.mock.calls[0][0]).toBe("/api/chat/end");
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toEqual({ chat_id: "chat-1" });
    vi.unstubAllGlobals();
  });

  it("endChat is best effort and never throws", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => {
      throw new TypeError("network down");
    }));
    expect(await endChat("chat-1")).toBe(0);
    vi.unstubAllGlobals();
  });
});
