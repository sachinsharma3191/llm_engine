// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { POST as adminPost } from "@/app/api/admin/[action]/route";

const call = (action: string) =>
  adminPost(new Request(`http://x/api/admin/${action}`, { method: "POST", body: "{}" }), { params: Promise.resolve({ action }) });

describe("model control proxy", () => {
  beforeEach(() => {
    process.env.ENGINE_API_URL = "http://127.0.0.1:1";
  });
  afterEach(() => {
    delete process.env.ENGINE_ALLOW_MODEL_CONTROL;
    delete process.env.ENGINE_ADMIN_TOKEN;
  });

  it("refuses model control unless the operator enables it", async () => {
    const response = await call("load");
    expect(response.status).toBe(403);
  });

  it("refuses when no admin token is configured on the console", async () => {
    process.env.ENGINE_ALLOW_MODEL_CONTROL = "1";
    expect((await call("load")).status).toBe(403);
  });

  it("only accepts the download and load actions", async () => {
    process.env.ENGINE_ALLOW_MODEL_CONTROL = "1";
    process.env.ENGINE_ADMIN_TOKEN = "t";
    expect((await call("unknown_action")).status).toBe(404);
  });
});
