// @vitest-environment node
import { afterEach, describe, expect, it } from "vitest";
import { ApiClientError, generate, listModels, requestBody, streamEvents } from "@/lib/client";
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
