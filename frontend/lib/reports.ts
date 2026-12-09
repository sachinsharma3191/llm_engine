/**
 * Operator reports: the shapes the engine returns, the arithmetic the charts need, and
 * the browser-side fetchers. Everything here is pure except the fetchers.
 */

/** Same order as the engine's REPORT_NAMES. */
export const REPORT_NAMES = [
  "overview",
  "requests",
  "latency",
  "ttft",
  "tpot",
  "throughput",
  "rejections",
  "errors",
  "breaker",
  "slo",
  "capacity",
] as const;

export type ReportName = (typeof REPORT_NAMES)[number];

export interface HistogramView {
  count: number;
  sum_seconds: number;
  mean_seconds: number | null;
  quantiles: { p50: number | null; p90: number | null; p95: number | null; p99: number | null };
  buckets: { le: number; count: number }[];
  above_max_bucket: number;
}

export interface Insight {
  severity: "ok" | "info" | "warning" | "critical";
  title: string;
  detail: string;
}

export interface Overview {
  report: "overview";
  model: string;
  sampled_at: number;
  headline: {
    requests_finished: number;
    requests_attempted: number;
    completed_share: number | null;
    tokens_total: number;
    latency_p95_seconds: number | null;
    ttft_p95_seconds: number | null;
    tpot_p50_seconds: number | null;
    availability: number | null;
    availability_burn: number | null;
    latency_burn: number | null;
    breaker: string;
    queue_depth: number;
    active_requests: number;
    kv_active: number;
    kv_total: number;
  };
  insights: Insight[];
}

export interface RequestsReport {
  report: "requests";
  model: string;
  sampled_at: number;
  outcomes: Record<"completed" | "cancelled" | "timeout" | "failed" | "rejected", number>;
  finished: number;
  attempted: number;
  completed_share: number | null;
}

export interface LatencyReport {
  report: "latency";
  model: string;
  sampled_at: number;
  overall: HistogramView;
  by_outcome: Record<"completed" | "cancelled" | "timeout" | "failed", HistogramView>;
}

export interface ThroughputReport {
  report: "throughput";
  model: string;
  sampled_at: number;
  tokens_total: number;
  steps: number;
  admitted: number;
  batch_size_mean: number | null;
  batch_size_max: number | null;
  preemptions: number;
}

export interface RejectionsReport {
  report: "rejections";
  model: string;
  sampled_at: number;
  by_reason: Record<string, number>;
  total: number;
}

export interface ErrorsReport {
  report: "errors";
  model: string;
  sampled_at: number;
  by_kind: Record<string, number>;
  measured_kinds: string[];
  retries: number;
  failures: number;
}

export interface BreakerReport {
  report: "breaker";
  model: string;
  sampled_at: number;
  state: "closed" | "open" | "half_open";
  transitions: Record<string, number>;
  opened_count: number;
}

export interface SloReport {
  report: "slo";
  model: string;
  sampled_at: number;
  eligible: number;
  unavailable: number;
  availability: number | null;
  availability_target: number;
  availability_burn: number | null;
  availability_budget_remaining: number;
  latency_eligible: number;
  latency_slow: number;
  latency_threshold_seconds: number;
  latency_burn: number | null;
  latency_budget_remaining: number;
  shed: number;
  cancelled: number;
  goodput_requests: number;
  http_eligible: number;
  http_unavailable: number;
  http_excluded: number;
  http_availability: number | null;
  http_availability_burn: number | null;
}

export interface CapacityReport {
  report: "capacity";
  model: string;
  sampled_at: number;
  kv: { total: number; active: number; cached: number; free: number; block_size: number; fragmentation: number };
  queue_depth: number;
  active_requests: number;
}

export interface TtftReport extends HistogramView {
  report: "ttft";
  model: string;
  sampled_at: number;
}

export interface TpotReport extends HistogramView {
  report: "tpot";
  model: string;
  sampled_at: number;
}

/** One live sample of the backend, as the page keeps it in memory. */
export interface Sample {
  t: number;
  tokens: number;
  attempted: number;
  queue: number;
  active: number;
}

export interface RatePoint {
  t: number;
  v: number;
}

/** Keep the window for the model it was collected from. A model switch starts a new one. */
export function appendSample(
  window: Sample[],
  next: Sample,
  windowModel: string,
  currentModel: string,
  max = 120,
): Sample[] {
  const base = windowModel === currentModel ? window : [];
  return [...base, next].slice(-max);
}

/**
 * Per-second rate of a counter between successive samples. An interval with no elapsed
 * time, or where the counter went backwards (a restart or model switch), produces no point.
 */
export function ratePoints<T extends { t: number }>(window: T[], value: (sample: T) => number): RatePoint[] {
  const points: RatePoint[] = [];
  for (let i = 1; i < window.length; i += 1) {
    const previous = window[i - 1];
    const current = window[i];
    const elapsed = current.t - previous.t;
    const delta = value(current) - value(previous);
    if (elapsed <= 0 || delta < 0) continue;
    points.push({ t: current.t, v: delta / elapsed });
  }
  return points;
}

/** A gauge is plotted as sampled. */
export function gaugePoints<T extends { t: number }>(window: T[], value: (sample: T) => number): RatePoint[] {
  return window.map((sample) => ({ t: sample.t, v: value(sample) }));
}

/** Per-bucket bars from cumulative bucket counts, plus one bar for values past the largest bound. */
export function bucketBars(view: HistogramView): { label: string; value: number }[] {
  const bars: { label: string; value: number }[] = [];
  let previous = 0;
  for (const bucket of view.buckets) {
    bars.push({ label: `≤ ${formatSeconds(bucket.le)}`, value: bucket.count - previous });
    previous = bucket.count;
  }
  const largest = view.buckets[view.buckets.length - 1];
  bars.push({
    label: largest ? `> ${formatSeconds(largest.le)}` : "all values",
    value: view.above_max_bucket,
  });
  return bars;
}

/** Durations: milliseconds below one second, seconds above. A dash for unknown. */
export function formatSeconds(value: number | null): string {
  if (value === null) return "—";
  if (value < 1) return `${Math.round(value * 1000)} ms`;
  return `${value.toFixed(2)} s`;
}

export function formatPercent(value: number | null, digits = 1): string {
  if (value === null) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

/** A burn rate. Null means too few events to judge, which is not the same as zero. */
export function formatBurn(value: number | null): string {
  if (value === null) return "not enough events";
  return `${value.toFixed(2)}×`;
}

export class ReportError extends Error {
  constructor(
    message: string,
    readonly status: number | null,
  ) {
    super(message);
  }
}

/** Fetch one report through the same-origin proxy. A network failure has no status. */
export async function fetchReport<T>(name: ReportName): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api/reports/${name}`, { cache: "no-store" });
  } catch {
    throw new ReportError("the inference engine is unreachable", null);
  }
  const body = (await response.json().catch(() => null)) as { error?: { message?: string } } | null;
  if (!response.ok) {
    throw new ReportError(body?.error?.message ?? `HTTP ${response.status}`, response.status);
  }
  return body as T;
}

export interface HistoryResponse<T> {
  layer: "backend" | "gateway";
  enabled: boolean;
  samples: T[];
}

export interface GatewaySample {
  t: number;
  layer: "gateway";
  requests: number;
  "2xx": number;
  "4xx": number;
  "5xx": number;
  upstream_calls: number;
  upstream_seconds: number;
  upstream_errors: number;
}

export interface BackendSample {
  t: number;
  layer: "backend";
  model: string;
  finished: number;
  attempted: number;
  tokens: number;
  queue: number;
  active: number;
  kv_active: number;
  kv_total: number;
  breaker: string;
  availability: number | null;
  burn_availability: number | null;
  burn_latency: number | null;
  latency_p95: number | null;
  ttft_p95: number | null;
  tpot_p50: number | null;
  critical: number;
  warning: number;
}

/** Recent samples of one layer, read from its history file through the proxy. */
export async function fetchHistory<T>(layer: "backend" | "gateway", limit = 720): Promise<HistoryResponse<T>> {
  const response = await fetch(`/api/reports/history/${layer}?limit=${limit}`, { cache: "no-store" });
  const body = (await response.json().catch(() => null)) as HistoryResponse<T> | { error?: { message?: string } } | null;
  if (!response.ok || body === null || !("samples" in body)) {
    const message = body && "error" in body ? body.error?.message : undefined;
    throw new ReportError(message ?? `history unavailable (HTTP ${response.status})`, response.status);
  }
  return body;
}
