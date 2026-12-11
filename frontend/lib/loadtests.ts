// Client-side helpers for the load-test console. The server re-validates every spec; these
// limits only keep the form honest and match the engine's limits.

export const LIMITS = {
  requests: { min: 1, max: 2000 },
  concurrency: { min: 1, max: 64 },
  rate: { min: 0.1, max: 50 },
  maxTokens: { min: 1, max: 256 },
  promptChars: 4000,
} as const;

export type RunState = "queued" | "running" | "completed" | "failed" | "interrupted";

export interface Summary {
  count: number;
  p50: number | null;
  p95: number | null;
  p99: number | null;
  mean: number | null;
}

export interface LoadRunReport {
  name: string;
  started_at: string;
  elapsed_s: number;
  target: string;
  spec: { mode: string; requests: number; max_tokens: number };
  failures: Record<string, number>;
  result: {
    outcomes: Record<string, number>;
    throughput: { offered_rps: number; completed_rps: number; generated_tokens_per_s: number; prompt_tokens_per_s: number };
    goodput: { goodput_rps: number; slo_attainment: number | null };
    latency_ms: Record<"ttft" | "tpot" | "itl" | "e2e" | "queue_wait", Summary>;
  };
}

export interface LoadRun {
  id: string;
  state: RunState;
  name: string;
  created_at: string;
  started_at?: string;
  finished_at?: string;
  requests: number;
  mode: string;
  error?: string;
  report?: LoadRunReport;
}

export interface LoadSpec {
  name: string;
  mode: "closed" | "open";
  concurrency: number;
  rate_rps: number;
  requests: number;
  max_tokens: number;
  prompt: string;
  ttft_ms: number | null;
  tpot_ms: number | null;
  e2e_ms: number | null;
}

export const DEFAULT_SPEC: LoadSpec = {
  name: "load test",
  mode: "closed",
  concurrency: 4,
  rate_rps: 1,
  requests: 20,
  max_tokens: 16,
  prompt: "Explain what a KV cache is in one sentence.",
  ttft_ms: null,
  tpot_ms: null,
  e2e_ms: null,
};

/** Returns the first problem with a spec, or null when it is within limits. */
export function specProblem(spec: LoadSpec): string | null {
  if (!spec.name.trim() || spec.name.length > 120) return "Name must be 1 to 120 characters.";
  if (spec.requests < LIMITS.requests.min || spec.requests > LIMITS.requests.max)
    return `Requests must be between ${LIMITS.requests.min} and ${LIMITS.requests.max}.`;
  if (spec.mode === "closed" && (spec.concurrency < LIMITS.concurrency.min || spec.concurrency > LIMITS.concurrency.max))
    return `Concurrency must be between ${LIMITS.concurrency.min} and ${LIMITS.concurrency.max}.`;
  if (spec.mode === "open" && (spec.rate_rps < LIMITS.rate.min || spec.rate_rps > LIMITS.rate.max))
    return `Rate must be between ${LIMITS.rate.min} and ${LIMITS.rate.max} requests/s.`;
  if (spec.max_tokens < LIMITS.maxTokens.min || spec.max_tokens > LIMITS.maxTokens.max)
    return `Max tokens must be between ${LIMITS.maxTokens.min} and ${LIMITS.maxTokens.max}.`;
  if (!spec.prompt.trim() || spec.prompt.length > LIMITS.promptChars)
    return `Prompt must be 1 to ${LIMITS.promptChars} characters.`;
  for (const value of [spec.ttft_ms, spec.tpot_ms, spec.e2e_ms]) {
    if (value !== null && !(value > 0)) return "Latency targets must be positive when set.";
  }
  return null;
}

/** The body the engine expects: open-loop fields only when the mode uses them. */
export function specBody(spec: LoadSpec): Record<string, unknown> {
  const body: Record<string, unknown> = {
    name: spec.name.trim(),
    mode: spec.mode,
    requests: spec.requests,
    max_tokens: spec.max_tokens,
    prompt: spec.prompt,
  };
  if (spec.mode === "closed") body.concurrency = spec.concurrency;
  else body.rate_rps = spec.rate_rps;
  if (spec.ttft_ms !== null) body.ttft_ms = spec.ttft_ms;
  if (spec.tpot_ms !== null) body.tpot_ms = spec.tpot_ms;
  if (spec.e2e_ms !== null) body.e2e_ms = spec.e2e_ms;
  return body;
}

export function isTerminal(state: RunState): boolean {
  return state === "completed" || state === "failed" || state === "interrupted";
}

/** A measured value in milliseconds, or "unavailable" when the engine did not measure it. */
export function formatMs(value: number | null | undefined): string {
  return value === null || value === undefined ? "unavailable" : `${value.toFixed(1)} ms`;
}

export function formatPercent(value: number | null | undefined): string {
  return value === null || value === undefined ? "unavailable" : `${(value * 100).toFixed(1)}%`;
}

export function formatRate(value: number | null | undefined, unit: string): string {
  return value === null || value === undefined ? "unavailable" : `${value.toFixed(2)} ${unit}`;
}

async function readError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { error?: { message?: string } };
    return body.error?.message ?? `request failed (${response.status})`;
  } catch {
    return `request failed (${response.status})`;
  }
}

export async function fetchRuns(): Promise<LoadRun[]> {
  const response = await fetch("/api/loadtests", { cache: "no-store" });
  if (!response.ok) throw new Error(await readError(response));
  return ((await response.json()) as { runs: LoadRun[] }).runs;
}

export async function fetchRun(id: string): Promise<LoadRun> {
  const response = await fetch(`/api/loadtests/${encodeURIComponent(id)}`, { cache: "no-store" });
  if (!response.ok) throw new Error(await readError(response));
  return (await response.json()) as LoadRun;
}

export async function startRun(spec: LoadSpec): Promise<LoadRun> {
  const response = await fetch("/api/loadtests", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(specBody(spec)),
  });
  if (!response.ok) throw new Error(await readError(response));
  return (await response.json()) as LoadRun;
}
