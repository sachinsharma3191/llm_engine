// @vitest-environment node
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { POST as completions } from "@/app/api/completions/route";
import { GET as models } from "@/app/api/models/route";
import { type Fixture, startFixture } from "./fixture-server";

let fixture: Fixture;

beforeAll(async () => {
  fixture = await startFixture({ tokens: ["ok", " ✓"] });
  process.env.ENGINE_API_URL = fixture.url;
  process.env.ENGINE_API_KEY = "server-side-secret";
});

afterAll(async () => {
  await fixture.close();
  delete process.env.ENGINE_API_URL;
  delete process.env.ENGINE_API_KEY;
});

describe("same-origin proxy routes", () => {
  it("streams the engine's completion through unchanged", async () => {
    const request = new Request("http://app.test/api/completions", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ prompt: "hi", stream: true, max_tokens: 4 }),
    });
    const response = await completions(request);
    expect(response.status).toBe(200);
    expect(response.headers.get("content-type")).toBe("text/event-stream");
    const text = await response.text();
    expect(text).toContain('"text":"ok"');
    expect(text).toContain("[DONE]");
    expect(fixture.lastBody()).toMatchObject({ prompt: "hi", stream: true });
    expect(fixture.lastHeaders().authorization).toBe("Bearer server-side-secret");
  });

  it("lists models through the proxy", async () => {
    const response = await models();
    expect(await response.json()).toMatchObject({ data: [{ id: "fixture/model" }] });
  });

  it("refuses oversized bodies before contacting the engine", async () => {
    const huge = "x".repeat(300 * 1024);
    const request = new Request("http://app.test/api/completions", {
      method: "POST",
      body: JSON.stringify({ prompt: huge }),
    });
    const response = await completions(request);
    expect(response.status).toBe(413);
    expect((await response.json()).error.type).toBe("invalid_request");
  });

  it("reports an unreachable engine as a stable error, not a crash", async () => {
    process.env.ENGINE_API_URL = "http://127.0.0.1:1";
    const response = await models();
    expect(response.status).toBe(502);
    expect((await response.json()).error.type).toBe("unavailable");
    process.env.ENGINE_API_URL = fixture.url;
  });

  it("never returns the server-side key to the browser", async () => {
    const response = await completions(
      new Request("http://app.test/api/completions", { method: "POST", body: JSON.stringify({ prompt: "x" }) }),
    );
    const headerText = JSON.stringify([...response.headers.entries()]);
    expect(headerText).not.toContain("server-side-secret");
  });
});
