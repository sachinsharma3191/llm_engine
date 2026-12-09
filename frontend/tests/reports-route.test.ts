import { afterEach, describe, expect, it, vi } from "vitest";
import { GET } from "@/app/api/reports/[name]/route";

afterEach(() => vi.unstubAllGlobals());

const call = (name: string) => GET(new Request(`http://localhost/api/reports/${name}`), { params: Promise.resolve({ name }) });

describe("reports proxy", () => {
  it("refuses names the engine does not serve without calling it", async () => {
    const fetchSpy = vi.fn();
    vi.stubGlobal("fetch", fetchSpy);
    const response = await call("../admin/models");
    expect(response.status).toBe(404);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("forwards a known report to the matching engine path", async () => {
    const fetchSpy = vi.fn(async (_input: RequestInfo | URL) => new Response('{"report":"slo"}', { status: 200, headers: { "content-type": "application/json" } }));
    vi.stubGlobal("fetch", fetchSpy);
    const response = await call("slo");
    expect(response.status).toBe(200);
    expect(String(fetchSpy.mock.calls[0][0])).toMatch(/\/v1\/reports\/slo$/);
  });

  it("answers 502 when the engine is unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => {
      throw new TypeError("fetch failed");
    }));
    const response = await call("requests");
    expect(response.status).toBe(502);
  });
});
