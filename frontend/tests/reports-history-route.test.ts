import { afterEach, describe, expect, it, vi } from "vitest";
import { GET } from "@/app/api/reports/history/[layer]/route";

afterEach(() => vi.unstubAllGlobals());

const call = (layer: string, query = "") =>
  GET(new Request(`http://localhost/api/reports/history/${layer}${query}`), { params: Promise.resolve({ layer }) });

describe("history proxy", () => {
  it("refuses layers the engine does not keep history for, without calling it", async () => {
    const fetchSpy = vi.fn();
    vi.stubGlobal("fetch", fetchSpy);
    const response = await call("../admin");
    expect(response.status).toBe(404);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("forwards a known layer with a bounded limit", async () => {
    const fetchSpy = vi.fn(async (_input: RequestInfo | URL) => new Response('{"samples":[]}', { status: 200 }));
    vi.stubGlobal("fetch", fetchSpy);
    await call("gateway", "?limit=999999");
    expect(String(fetchSpy.mock.calls[0][0])).toMatch(/\/v1\/history\/gateway\?limit=5000$/);
  });

  it("falls back to the default limit for a malformed one", async () => {
    const fetchSpy = vi.fn(async (_input: RequestInfo | URL) => new Response('{"samples":[]}', { status: 200 }));
    vi.stubGlobal("fetch", fetchSpy);
    await call("backend", "?limit=abc");
    expect(String(fetchSpy.mock.calls[0][0])).toMatch(/\/v1\/history\/backend\?limit=720$/);
  });

  it("answers 502 when the engine is unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => {
      throw new TypeError("fetch failed");
    }));
    expect((await call("backend")).status).toBe(502);
  });
});
