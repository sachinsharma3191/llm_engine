"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import {
  DEFAULT_SPEC,
  type LoadRun,
  type LoadSpec,
  type Summary,
  fetchRun,
  fetchRuns,
  formatMs,
  formatPercent,
  isTerminal,
  specProblem,
  startRun,
} from "@/lib/loadtests";

const LIST_POLL_MS = 3000;
const DETAIL_POLL_MS = 1500;
const LATENCY_KEYS = ["ttft", "tpot", "itl", "e2e", "queue_wait"] as const;
const LATENCY_LABELS: Record<(typeof LATENCY_KEYS)[number], string> = {
  ttft: "Time to first token",
  tpot: "Time per output token",
  itl: "Inter-token latency",
  e2e: "End to end",
  queue_wait: "Queue wait",
};

function StateBadge({ state }: { state: LoadRun["state"] }) {
  return <span className={`lt-state lt-state-${state}`}>{state}</span>;
}

function Stat({ label, value, unit, hint }: { label: string; value: string; unit?: string; hint?: string }) {
  return (
    <div className="lt-stat">
      <span className="lt-stat-label">{label}</span>
      <span className="lt-stat-value">
        {value}
        {unit ? <small>{unit}</small> : null}
      </span>
      {hint ? <span className="lt-stat-hint">{hint}</span> : null}
    </div>
  );
}

/** A p50 to p99 bar. Bars are scaled to the slowest percentile in the set, so shapes compare across metrics. */
function LatencyBar({ stats, scale }: { stats: Summary; scale: number }) {
  if (stats.p50 === null || stats.p99 === null || scale <= 0) {
    return <span className="lt-bar-empty">no samples</span>;
  }
  const p50 = Math.max(2, (stats.p50 / scale) * 100);
  const p95 = stats.p95 === null ? p50 : Math.max(p50, (stats.p95 / scale) * 100);
  const p99 = Math.max(p95, (stats.p99 / scale) * 100);
  return (
    <div className="lt-bar" aria-hidden>
      <span className="lt-bar-band" style={{ width: `${p99}%` }} />
      <span className="lt-bar-band lt-bar-band-95" style={{ width: `${p95}%` }} />
      <span className="lt-bar-band lt-bar-band-50" style={{ width: `${p50}%` }} />
    </div>
  );
}

function OutcomeChips({ outcomes }: { outcomes: Record<string, number> }) {
  return (
    <div className="lt-chips">
      {Object.entries(outcomes)
        .filter(([, n]) => n > 0)
        .map(([name, n]) => (
          <span key={name} className={name === "completed" ? "lt-chip lt-chip-ok" : "lt-chip lt-chip-warn"}>
            {name} · {n}
          </span>
        ))}
    </div>
  );
}

export default function LoadTestsPage() {
  const [runs, setRuns] = useState<LoadRun[] | null>(null);
  const [selected, setSelected] = useState<LoadRun | null>(null);
  const [spec, setSpec] = useState<LoadSpec>(DEFAULT_SPEC);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  const refreshList = useCallback(async () => {
    try {
      setRuns(await fetchRuns());
      setError(null);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Could not load the runs.");
    }
  }, []);

  useEffect(() => {
    void refreshList();
  }, [refreshList]);

  const anyActive = runs?.some((run) => !isTerminal(run.state)) ?? false;
  useEffect(() => {
    if (!anyActive) return;
    const timer = setInterval(() => void refreshList(), LIST_POLL_MS);
    return () => clearInterval(timer);
  }, [anyActive, refreshList]);

  const selectedId = selected?.id;
  const selectedActive = selected !== null && !isTerminal(selected.state);
  useEffect(() => {
    if (!selectedId || !selectedActive) return;
    const timer = setInterval(async () => {
      try {
        setSelected(await fetchRun(selectedId));
      } catch {
        /* keep the last view; the list poll reports connection problems */
      }
    }, DETAIL_POLL_MS);
    return () => clearInterval(timer);
  }, [selectedId, selectedActive]);

  async function choose(id: string) {
    try {
      setSelected(await fetchRun(id));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Could not load that run.");
    }
  }

  async function start() {
    const problem = specProblem(spec);
    if (problem) {
      setError(problem);
      return;
    }
    setPending(true);
    try {
      const created = await startRun(spec);
      setError(null);
      await refreshList();
      setSelected(created);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Could not start the load test.");
    } finally {
      setPending(false);
    }
  }

  const problem = specProblem(spec);
  const running = runs?.some((run) => !isTerminal(run.state)) ?? false;
  const report = selected?.report;
  const latencyScale = report
    ? Math.max(0, ...LATENCY_KEYS.map((key) => report.result.latency_ms[key].p99 ?? 0))
    : 0;
  const completedCount = runs?.filter((run) => run.state === "completed").length ?? 0;

  const field = (key: keyof LoadSpec) => ({
    value: spec[key] as string | number,
    onChange: (value: string) => setSpec({ ...spec, [key]: value }),
  });
  const numberField = (key: "concurrency" | "rate_rps" | "requests" | "max_tokens") => ({
    value: spec[key],
    onChange: (raw: string) => setSpec({ ...spec, [key]: Number(raw) }),
  });
  const optionalField = (key: "ttft_ms" | "tpot_ms" | "e2e_ms") => ({
    value: spec[key] ?? "",
    onChange: (raw: string) => setSpec({ ...spec, [key]: raw === "" ? null : Number(raw) }),
  });

  return (
    <main className="admin-shell">
      <header className="admin-header">
        <div>
          <p className="admin-eyebrow">
            <Link href="/admin">Admin</Link> / Load tests
          </p>
          <h1>Load tests</h1>
          <p className="admin-lede">Drive traffic at the engine and read what the client sees: first-token time, token pacing, goodput.</p>
        </div>
        <Link className="admin-back" href="/">← Console</Link>
      </header>

      <div className="lt-stats">
        <Stat label="Runs" value={String(runs?.length ?? 0)} />
        <Stat label="Completed" value={String(completedCount)} />
        <Stat label="Status" value={running ? "Running" : "Idle"} hint={running ? "One run at a time" : "Ready to start"} />
        <Stat
          label="Last goodput"
          value={report ? report.result.goodput.goodput_rps.toFixed(2) : "—"}
          unit={report ? "req/s" : undefined}
          hint={report ? `SLO attainment ${formatPercent(report.result.goodput.slo_attainment)}` : "Select a run"}
        />
      </div>

      {error ? (
        <div className="lt-alert" role="alert">
          {error}
        </div>
      ) : null}

      <div className="lt-layout">
        <section className="lt-card lt-form">
          <div className="lt-card-head">
            <h2>New run</h2>
            <span className={problem ? "lt-pill lt-pill-warn" : "lt-pill lt-pill-ok"}>{problem ? "Check input" : "Ready"}</span>
          </div>

          <label className="lt-field">
            <span>Name</span>
            <input {...field("name")} onChange={(e) => setSpec({ ...spec, name: e.target.value })} />
          </label>

          <div className="lt-segment" role="radiogroup" aria-label="Load mode">
            {(["closed", "open"] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                role="radio"
                aria-checked={spec.mode === mode}
                className={spec.mode === mode ? "lt-seg lt-seg-on" : "lt-seg"}
                onClick={() => setSpec({ ...spec, mode })}
              >
                <strong>{mode === "closed" ? "Closed loop" : "Open loop"}</strong>
                <small>{mode === "closed" ? "Fixed concurrency" : "Fixed arrival rate"}</small>
              </button>
            ))}
          </div>

          <div className="lt-grid">
            {spec.mode === "closed" ? (
              <label className="lt-field">
                <span>Concurrency</span>
                <input type="number" min={1} max={64} {...numberField("concurrency")} onChange={(e) => numberField("concurrency").onChange(e.target.value)} />
              </label>
            ) : (
              <label className="lt-field">
                <span>Rate (req/s)</span>
                <input type="number" step="0.1" min={0.1} max={50} {...numberField("rate_rps")} onChange={(e) => numberField("rate_rps").onChange(e.target.value)} />
              </label>
            )}
            <label className="lt-field">
              <span>Requests</span>
              <input type="number" min={1} max={2000} {...numberField("requests")} onChange={(e) => numberField("requests").onChange(e.target.value)} />
            </label>
            <label className="lt-field">
              <span>Max tokens</span>
              <input type="number" min={1} max={256} {...numberField("max_tokens")} onChange={(e) => numberField("max_tokens").onChange(e.target.value)} />
            </label>
          </div>

          <label className="lt-field">
            <span>Prompt</span>
            <textarea rows={2} {...field("prompt")} onChange={(e) => setSpec({ ...spec, prompt: e.target.value })} />
          </label>

          <details className="lt-targets">
            <summary>Latency targets (optional)</summary>
            <div className="lt-grid">
              <label className="lt-field">
                <span>TTFT ms</span>
                <input type="number" {...optionalField("ttft_ms")} onChange={(e) => optionalField("ttft_ms").onChange(e.target.value)} />
              </label>
              <label className="lt-field">
                <span>TPOT ms</span>
                <input type="number" {...optionalField("tpot_ms")} onChange={(e) => optionalField("tpot_ms").onChange(e.target.value)} />
              </label>
              <label className="lt-field">
                <span>End-to-end ms</span>
                <input type="number" {...optionalField("e2e_ms")} onChange={(e) => optionalField("e2e_ms").onChange(e.target.value)} />
              </label>
            </div>
          </details>

          <p className="lt-hint">{problem ?? "Within limits. The engine applies the same limits on its side."}</p>
          <button className="lt-primary" type="button" disabled={pending || running || problem !== null} onClick={() => void start()}>
            {running ? "A run is in progress" : pending ? "Starting…" : "Start load test"}
          </button>
        </section>

        <section className="lt-card lt-runs">
          <div className="lt-card-head">
            <h2>Runs</h2>
            {runs ? <span className="lt-muted">{runs.length} total</span> : null}
          </div>
          {runs === null ? <p className="lt-muted">Loading…</p> : null}
          {runs !== null && runs.length === 0 ? (
            <div className="lt-empty">
              <strong>No load tests yet</strong>
              <span>Start one on the left. Results appear here and stay on disk.</span>
            </div>
          ) : null}
          <ul className="lt-run-list">
            {runs?.map((run) => (
              <li key={run.id}>
                <button
                  type="button"
                  className={selected?.id === run.id ? "lt-run lt-run-on" : "lt-run"}
                  onClick={() => void choose(run.id)}
                >
                  <span className="lt-run-name">{run.name}</span>
                  <StateBadge state={run.state} />
                  <span className="lt-run-meta">
                    {run.mode} · {run.requests} req · {new Date(run.created_at).toLocaleString()}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      </div>

      {selected ? (
        <section className="lt-card lt-detail">
          <div className="lt-card-head">
            <div>
              <h2>{selected.name}</h2>
              <span className="lt-muted">{selected.id}</span>
            </div>
            <StateBadge state={selected.state} />
          </div>

          {selected.error ? <div className="lt-alert">Failed: {selected.error}</div> : null}
          {!report ? (
            <p className="lt-muted">{isTerminal(selected.state) ? "No report for this run." : "Running. Results appear when it finishes."}</p>
          ) : (
            <>
              <div className="lt-stats">
                <Stat label="Completed" value={report.result.throughput.completed_rps.toFixed(2)} unit="req/s" />
                <Stat label="Generated" value={report.result.throughput.generated_tokens_per_s.toFixed(1)} unit="tok/s" />
                <Stat label="Goodput" value={report.result.goodput.goodput_rps.toFixed(2)} unit="req/s" />
                <Stat label="SLO attainment" value={formatPercent(report.result.goodput.slo_attainment)} />
              </div>

              <div className="lt-latency">
                {LATENCY_KEYS.map((key) => {
                  const stats = report.result.latency_ms[key];
                  return (
                    <div className="lt-latency-row" key={key}>
                      <div className="lt-latency-name">
                        <strong>{LATENCY_LABELS[key]}</strong>
                        <small>{stats.count} samples</small>
                      </div>
                      <LatencyBar stats={stats} scale={latencyScale} />
                      <div className="lt-latency-nums">
                        <span>
                          p50 <b>{formatMs(stats.p50)}</b>
                        </span>
                        <span>
                          p95 <b>{formatMs(stats.p95)}</b>
                        </span>
                        <span>
                          p99 <b>{formatMs(stats.p99)}</b>
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="lt-footer">
                <OutcomeChips outcomes={report.result.outcomes} />
                <a className="lt-link" href={`/api/loadtests/${selected.id}/summary`}>
                  Download summary (Markdown)
                </a>
              </div>
            </>
          )}
        </section>
      ) : null}
    </main>
  );
}
