import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GET as listRuns, POST as startRun } from "@/app/api/loadtests/route";
import { GET as getRun } from "@/app/api/loadtests/[id]/route";
import { GET as getSummary } from "@/app/api/loadtests/[id]/summary/route";
import { DEFAULT_SPEC, formatMs, formatPercent, isTerminal, specBody, specProblem } from "@/lib/loadtests";

const RUN = "lt-0123456789abcdef";

beforeEach(() => {
  vi.stubEnv("ENGINE_ALLOW_LOADTEST", "1");
  vi.stubEnv("ENGINE_ADMIN_TOKEN", "server-only-token");
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe("load-test proxy gating", () => {
  it("refuses every route unless the console allows load tests, without calling the engine", async () => {
    vi.stubEnv("ENGINE_ALLOW_LOADTEST", "0");
    const fetchSpy = vi.fn();
    vi.stubGlobal("fetch", fetchSpy);
    expect((await listRuns()).status).toBe(403);
    expect((await startRun(new Request("http://x/api/loadtests", { method: "POST", body: "{}" }))).status).toBe(403);
    expect((await getRun(new Request("http://x"), { params: Promise.resolve({ id: RUN }) })).status).toBe(403);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("attaches the admin token on the server when it forwards a start", async () => {
    const fetchSpy = vi.fn(async () => new Response('{"id":"lt-1"}', { status: 202, headers: { "content-type": "application/json" } }));
    vi.stubGlobal("fetch", fetchSpy);
    const response = await startRun(new Request("http://x/api/loadtests", { method: "POST", body: '{"requests":1}' }));
    expect(response.status).toBe(202);
    const [url, init] = fetchSpy.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toMatch(/\/admin\/loadtests$/);
    expect((init.headers as Record<string, string>)["x-admin-token"]).toBe("server-only-token");
  });

  it("answers 502 when the engine is unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => {
      throw new TypeError("fetch failed");
    }));
    expect((await listRuns()).status).toBe(502);
  });

  it("rejects a malformed run id before calling the engine", async () => {
    const fetchSpy = vi.fn();
    vi.stubGlobal("fetch", fetchSpy);
    const response = await getRun(new Request("http://x"), { params: Promise.resolve({ id: "../secret" }) });
    expect(response.status).toBe(404);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("serves the summary as markdown for a valid run", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("# Load test: x\n", { status: 200 })));
    const response = await getSummary(new Request("http://x"), { params: Promise.resolve({ id: RUN }) });
    expect(response.headers.get("content-type")).toMatch(/text\/markdown/);
    expect(await response.text()).toContain("# Load test");
  });
});

describe("load-test spec limits", () => {
  it("accepts the default spec", () => {
    expect(specProblem(DEFAULT_SPEC)).toBeNull();
  });

  it("names the first limit a spec breaks", () => {
    expect(specProblem({ ...DEFAULT_SPEC, requests: 0 })).toMatch(/Requests must be between/);
    expect(specProblem({ ...DEFAULT_SPEC, concurrency: 999 })).toMatch(/Concurrency/);
    expect(specProblem({ ...DEFAULT_SPEC, mode: "open", rate_rps: 500 })).toMatch(/Rate/);
    expect(specProblem({ ...DEFAULT_SPEC, prompt: "   " })).toMatch(/Prompt/);
    expect(specProblem({ ...DEFAULT_SPEC, ttft_ms: 0 })).toMatch(/Latency targets/);
  });

  it("sends only the fields the chosen mode uses", () => {
    const closed = specBody({ ...DEFAULT_SPEC, mode: "closed", concurrency: 3, rate_rps: 9 });
    expect(closed.concurrency).toBe(3);
    expect(closed).not.toHaveProperty("rate_rps");
    const open = specBody({ ...DEFAULT_SPEC, mode: "open", rate_rps: 2 });
    expect(open.rate_rps).toBe(2);
    expect(open).not.toHaveProperty("concurrency");
  });

  it("omits latency targets that are not set", () => {
    expect(specBody(DEFAULT_SPEC)).not.toHaveProperty("ttft_ms");
    expect(specBody({ ...DEFAULT_SPEC, ttft_ms: 250 }).ttft_ms).toBe(250);
  });
});

describe("display helpers", () => {
  it("shows unmeasured values as unavailable, not zero", () => {
    expect(formatMs(null)).toBe("unavailable");
    expect(formatPercent(null)).toBe("unavailable");
    expect(formatMs(12.34)).toBe("12.3 ms");
    expect(formatPercent(0.5)).toBe("50.0%");
  });

  it("treats completed, failed and interrupted as terminal", () => {
    expect(isTerminal("completed")).toBe(true);
    expect(isTerminal("failed")).toBe(true);
    expect(isTerminal("interrupted")).toBe(true);
    expect(isTerminal("running")).toBe(false);
  });
});
