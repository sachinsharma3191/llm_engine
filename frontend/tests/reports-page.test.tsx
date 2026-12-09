import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import ReportsPage from "@/app/reports/page";
import { REPORT_NAMES } from "@/lib/reports";

const hist = (count: number) => ({
  count,
  sum_seconds: count * 0.4,
  mean_seconds: count ? 0.4 : null,
  quantiles: { p50: 0.3, p90: 0.8, p95: 0.9, p99: 1.2 },
  buckets: [
    { le: 0.5, count },
    { le: 1, count },
  ],
  above_max_bucket: 0,
});

const reports: Record<string, unknown> = {
  overview: {
    report: "overview",
    model: "Qwen/Qwen2.5-0.5B-Instruct",
    sampled_at: 100,
    headline: {
      requests_finished: 12,
      requests_attempted: 13,
      completed_share: 0.92,
      tokens_total: 480,
      latency_p95_seconds: 0.9,
      ttft_p95_seconds: 0.2,
      tpot_p50_seconds: 0.02,
      availability: 1,
      breaker: "closed",
      queue_depth: 0,
      active_requests: 0,
    },
    insights: [{ severity: "critical", title: "Circuit breaker is open", detail: "Repeated engine failures." }],
  },
  requests: {
    outcomes: { completed: 11, cancelled: 0, timeout: 0, failed: 1, rejected: 1 },
    finished: 12,
    attempted: 13,
    completed_share: 0.92,
  },
  latency: {
    overall: hist(12),
    by_outcome: { completed: hist(11), cancelled: hist(0), timeout: hist(0), failed: hist(1) },
  },
  ttft: hist(12),
  tpot: hist(11),
  throughput: { tokens_total: 480, steps: 90, admitted: 13, batch_size_mean: 2.5, batch_size_max: 4, preemptions: 0 },
  rejections: { by_reason: { queue_full: 1, breaker_open: 0, not_accepting: 0, invalid: 0 }, total: 1 },
  errors: { by_kind: { transient: 0, permanent: 1, transport: 0, worker: 0 }, retries: 0, failures: 1 },
  breaker: { state: "closed", transitions: { closed: 1, open: 0, half_open: 0 }, opened_count: 0 },
  slo: {
    eligible: 12,
    unavailable: 0,
    availability: 1,
    availability_target: 0.99,
    availability_burn: 0,
    availability_budget_remaining: 1,
    latency_eligible: 11,
    latency_slow: 0,
    latency_threshold_seconds: 1,
    latency_burn: 0,
    latency_budget_remaining: 1,
    shed: 1,
    cancelled: 0,
  },
  capacity: {
    kv: { total: 100, active: 10, cached: 5, free: 85, block_size: 16, fragmentation: 0.1 },
    queue_depth: 0,
    active_requests: 0,
  },
};

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      const name = url.replace("/api/reports/", "");
      if (name in reports) return json(reports[name]);
      throw new Error(`unexpected ${url}`);
    }),
  );
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("Reports page", () => {
  it("requests every report endpoint on load", async () => {
    render(<ReportsPage />);
    await screen.findByText("Circuit breaker is open");
    const requested = (fetch as unknown as ReturnType<typeof vi.fn>).mock.calls.map((call) => String(call[0]));
    for (const name of REPORT_NAMES) {
      expect(requested).toContain(`/api/reports/${name}`);
    }
  });

  it("shows the insights, headline numbers and the SLO state", async () => {
    render(<ReportsPage />);
    expect(await screen.findByText("Circuit breaker is open")).toBeTruthy();
    expect(screen.getByText("Finished requests")).toBeTruthy();
    const tile = screen.getByText("Finished requests").closest(".kpi") as HTMLElement;
    expect(within(tile).getByText("12")).toBeTruthy();
    expect(screen.getByText("92.0%")).toBeTruthy();
    expect(screen.getByText("Availability burn")).toBeTruthy();
    expect(screen.getByText("Latency")).toBeTruthy();
  });

  it("says when the engine is unreachable and keeps the page usable", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => {
      throw new TypeError("fetch failed");
    }));
    render(<ReportsPage />);
    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByText(/engine is unreachable/)).toBeTruthy();
  });

  it("names only the reports that failed when some succeed", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const name = String(input).replace("/api/reports/", "");
        if (name === "slo") return json({ error: { type: "unavailable", message: "down" } }, 503);
        return json(reports[name]);
      }),
    );
    render(<ReportsPage />);
    expect(await screen.findByText(/Some reports are unavailable: slo/)).toBeTruthy();
  });
});
