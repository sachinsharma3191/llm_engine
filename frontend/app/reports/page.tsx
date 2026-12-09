"use client";

import Link from "next/link";
import { type ReactNode, useCallback, useEffect, useState } from "react";
import {
  type BackendSample,
  type BreakerReport,
  type CapacityReport,
  type ErrorsReport,
  type GatewaySample,
  type HistogramView,
  type LatencyReport,
  type Overview,
  type RatePoint,
  type RejectionsReport,
  type ReportName,
  REPORT_NAMES,
  type RequestsReport,
  type Sample,
  type SloReport,
  type ThroughputReport,
  type TpotReport,
  type TtftReport,
  appendSample,
  bucketBars,
  fetchHistory,
  fetchReport,
  formatBurn,
  formatPercent,
  formatSeconds,
  gaugePoints,
  ratePoints,
} from "@/lib/reports";

const LIVE_MS = 5000;
const HISTORY_MS = 15000;

interface Loaded {
  overview?: Overview;
  requests?: RequestsReport;
  latency?: LatencyReport;
  ttft?: TtftReport;
  tpot?: TpotReport;
  throughput?: ThroughputReport;
  rejections?: RejectionsReport;
  errors?: ErrorsReport;
  breaker?: BreakerReport;
  slo?: SloReport;
  capacity?: CapacityReport;
}

/** Plain-language labels for the outcome rows. */
const OUTCOME_LABELS: Record<string, string> = {
  completed: "completed",
  cancelled: "cancelled by client",
  timeout: "timed out",
  failed: "engine failure",
  rejected: "refused at admission",
};

const REJECT_LABELS: Record<string, string> = {
  queue_full: "queue full",
  breaker_open: "breaker open",
  not_accepting: "draining or starting",
  invalid: "invalid request",
};

function Spark({ points, empty, format }: { points: RatePoint[]; empty: string; format: (v: number) => string }) {
  if (points.length < 2) {
    return <p className="rep-empty">{empty}</p>;
  }
  const width = 300;
  const height = 60;
  const times = points.map((p) => p.t);
  const values = points.map((p) => p.v);
  const t0 = Math.min(...times);
  const t1 = Math.max(...times);
  const vMax = Math.max(...values, 1e-9);
  const x = (t: number) => (t1 === t0 ? width : ((t - t0) / (t1 - t0)) * width);
  const y = (v: number) => height - (v / vMax) * (height - 4) - 2;
  const line = points.map((p) => `${x(p.t).toFixed(1)},${y(p.v).toFixed(1)}`).join(" ");
  return (
    <div className="rep-spark">
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img" aria-label="trend">
        <polyline points={line} fill="none" stroke="var(--accent)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
      </svg>
      <span className="rep-spark-last">latest {format(values[values.length - 1])}</span>
    </div>
  );
}

function Bars({ view }: { view: HistogramView }) {
  const bars = bucketBars(view);
  const max = Math.max(...bars.map((b) => b.value), 1);
  return (
    <ul className="rep-bars">
      {bars.map((bar) => (
        <li key={bar.label}>
          <span className="rep-bar-label">{bar.label}</span>
          <span className="rep-bar-track">
            <span className="rep-bar-fill" style={{ width: `${(bar.value / max) * 100}%` }} />
          </span>
          <span className="rep-bar-value">{bar.value}</span>
        </li>
      ))}
    </ul>
  );
}

function Kpi({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="kpi">
      <span className="kpi-label">{label}</span>
      <strong className="kpi-value">{value}</strong>
    </div>
  );
}

function Card({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="rep-panel">
      <h2>{title}</h2>
      {children}
    </section>
  );
}

export default function ReportsPage() {
  const [loaded, setLoaded] = useState<Loaded>({});
  const [failures, setFailures] = useState<Partial<Record<ReportName, string>>>({});
  const [unreachable, setUnreachable] = useState(false);
  const [allFailedMessage, setAllFailedMessage] = useState<string | null>(null);
  const [live, setLive] = useState<{ model: string | null; samples: Sample[] }>({ model: null, samples: [] });
  const [backend, setBackend] = useState<BackendSample[] | null>(null);
  const [gateway, setGateway] = useState<GatewaySample[] | null>(null);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [sampledAt, setSampledAt] = useState<number | null>(null);

  const refreshReports = useCallback(async () => {
    const results = await Promise.allSettled(REPORT_NAMES.map((name) => fetchReport(name)));
    const next: Loaded = {};
    const nextFailures: Partial<Record<ReportName, string>> = {};
    // A missing engine shows as no connection (null) or as a 502 from the proxy or gateway.
    let allUnreachable = true;
    let firstMessage: string | null = null;
    results.forEach((result, index) => {
      const name = REPORT_NAMES[index];
      if (result.status === "fulfilled") {
        (next as Record<string, unknown>)[name] = result.value;
      } else {
        const message = result.reason instanceof Error ? result.reason.message : "failed";
        nextFailures[name] = message;
        firstMessage ??= message;
        const status = (result.reason as { status?: number | null }).status ?? null;
        if (status !== null && status !== 502) allUnreachable = false;
      }
    });
    const everyFailed = Object.keys(nextFailures).length === REPORT_NAMES.length;
    setLoaded((previous) => ({ ...previous, ...next }));
    setFailures(nextFailures);
    setUnreachable(everyFailed && allUnreachable);
    setAllFailedMessage(everyFailed && !allUnreachable ? (firstMessage ?? "no reports") : null);
    const overview = next.overview;
    if (overview) {
      setSampledAt(overview.sampled_at);
      const head = overview.headline;
      setLive((previous) => {
        const sample: Sample = {
          t: overview.sampled_at,
          tokens: head.tokens_total,
          attempted: head.requests_attempted,
          queue: head.queue_depth,
          active: head.active_requests,
        };
        const samples = appendSample(previous.samples, sample, previous.model ?? overview.model, overview.model);
        return { model: overview.model, samples };
      });
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    const [backendResult, gatewayResult] = await Promise.allSettled([
      fetchHistory<BackendSample>("backend"),
      fetchHistory<GatewaySample>("gateway"),
    ]);
    setBackend(backendResult.status === "fulfilled" && backendResult.value.enabled ? backendResult.value.samples : null);
    setGateway(gatewayResult.status === "fulfilled" && gatewayResult.value.enabled ? gatewayResult.value.samples : null);
    const problems = [backendResult, gatewayResult].filter((r) => r.status === "rejected").length;
    setHistoryError(problems ? "Some history is unavailable; the live panels still update." : null);
  }, []);

  useEffect(() => {
    void refreshReports();
    const timer = setInterval(() => void refreshReports(), LIVE_MS);
    return () => clearInterval(timer);
  }, [refreshReports]);

  useEffect(() => {
    void refreshHistory();
    const timer = setInterval(() => void refreshHistory(), HISTORY_MS);
    return () => clearInterval(timer);
  }, [refreshHistory]);

  const failedNames = REPORT_NAMES.filter((name) => failures[name] !== undefined);
  const { overview, requests, latency, ttft, tpot, rejections, errors, breaker, slo, capacity, throughput } = loaded;
  const head = overview?.headline;

  return (
    <main className="rep-page">
      <header className="rep-head">
        <div>
          <p className="muted small">
            <Link href="/">← Console</Link>
          </p>
          <h1>Reports</h1>
          <p className="muted small">
            {overview ? `Model ${overview.model}` : "Waiting for the first sample"}
            {sampledAt ? ` · sampled ${new Date(sampledAt * 1000).toLocaleTimeString()}` : ""}
          </p>
        </div>
      </header>

      {unreachable ? (
        <p role="alert" className="rep-notice critical">
          The inference engine is unreachable, so no reports are available. This page retries every few seconds.
        </p>
      ) : allFailedMessage ? (
        <p role="alert" className="rep-notice critical">
          No reports are available: {allFailedMessage}
        </p>
      ) : failedNames.length > 0 ? (
        <p role="alert" className="rep-notice warning">
          Some reports are unavailable: {failedNames.join(", ")}
        </p>
      ) : null}

      {overview ? (
        <section className="rep-panel">
          <h2>Findings</h2>
          <ul className="rep-insights">
            {overview.insights.map((item) => (
              <li key={item.title} className={`rep-insight ${item.severity}`}>
                <strong>{item.title}</strong>
                <span>{item.detail}</span>
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      {head ? (
        <div className="rep-kpis">
          <Kpi label="Finished requests" value={head.requests_finished} />
          <Kpi label="Completed" value={formatPercent(head.completed_share)} />
          <Kpi label="Availability" value={formatPercent(head.availability)} />
          <Kpi label="Tokens generated" value={head.tokens_total} />
          <Kpi label="p95 latency" value={formatSeconds(head.latency_p95_seconds)} />
          <Kpi label="p95 first token" value={formatSeconds(head.ttft_p95_seconds)} />
          <Kpi label="In flight" value={head.active_requests + head.queue_depth} />
          <Kpi label="Breaker" value={head.breaker.replace("_", " ")} />
        </div>
      ) : null}

      <section className="rep-panel">
        <h2>Service levels</h2>
        {slo ? (
          <div className="rep-cards">
            <div className="rep-card">
              <span className="rep-card-label">Availability burn</span>
              <strong>{formatBurn(slo.availability_burn)}</strong>
              <span className="muted small">target {formatPercent(slo.availability_target, 2)}</span>
            </div>
            <div className="rep-card">
              <span className="rep-card-label">Latency burn</span>
              <strong>{formatBurn(slo.latency_burn)}</strong>
              <span className="muted small">within {formatSeconds(slo.latency_threshold_seconds)}</span>
            </div>
            <div className="rep-card">
              <span className="rep-card-label">Availability budget left</span>
              <strong>{formatPercent(slo.availability_budget_remaining)}</strong>
            </div>
            <div className="rep-card">
              <span className="rep-card-label">Latency budget left</span>
              <strong>{formatPercent(slo.latency_budget_remaining)}</strong>
            </div>
            <div className="rep-card">
              <span className="rep-card-label">Client-visible availability</span>
              <strong>{formatPercent(slo.http_availability, 2)}</strong>
              <span className="muted small">{slo.http_unavailable} bad of {slo.http_eligible}</span>
            </div>
            <div className="rep-card">
              <span className="rep-card-label">Refused at admission</span>
              <strong>{slo.shed}</strong>
            </div>
          </div>
        ) : (
          <p className="rep-empty">Not available yet.</p>
        )}
      </section>

      <section className="rep-panel">
        <h2>Trends</h2>
        <div className="rep-trends">
          <figure>
            <figcaption>Tokens per second, live</figcaption>
            <Spark
              points={ratePoints(live.samples, (s) => s.tokens)}
              empty="Collecting samples…"
              format={(v) => `${v.toFixed(1)} tok/s`}
            />
          </figure>
          <figure>
            <figcaption>Queue depth, live</figcaption>
            <Spark
              points={gaugePoints(live.samples, (s) => s.queue)}
              empty="Collecting samples…"
              format={(v) => `${Math.round(v)} waiting`}
            />
          </figure>
          <figure>
            <figcaption>Tokens per second, history</figcaption>
            <Spark
              points={backend ? ratePoints(backend, (s) => s.tokens) : []}
              empty="No backend history yet."
              format={(v) => `${v.toFixed(1)} tok/s`}
            />
          </figure>
          <figure>
            <figcaption>Gateway requests per second, history</figcaption>
            <Spark
              points={gateway ? ratePoints(gateway, (s) => s.requests) : []}
              empty="No gateway history yet."
              format={(v) => `${v.toFixed(2)} req/s`}
            />
          </figure>
          <figure>
            <figcaption>Gateway server errors per second, history</figcaption>
            <Spark
              points={gateway ? ratePoints(gateway, (s) => s["5xx"]) : []}
              empty="No gateway history yet."
              format={(v) => `${v.toFixed(2)} 5xx/s`}
            />
          </figure>
        </div>
        {historyError ? <p className="muted small">{historyError}</p> : null}
      </section>

      <section className="rep-grid">
        <Card title="Latency">
          {latency ? (
            <>
              <Bars view={latency.overall} />
              <table className="rep-table">
                <thead>
                  <tr>
                    <th>Outcome</th>
                    <th>Count</th>
                    <th>Mean</th>
                    <th>p95</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(latency.by_outcome).map(([outcome, view]) => (
                    <tr key={outcome}>
                      <td>{outcome}</td>
                      <td>{view.count}</td>
                      <td>{formatSeconds(view.mean_seconds)}</td>
                      <td>{formatSeconds(view.quantiles.p95)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : (
            <p className="rep-empty">Not available yet.</p>
          )}
        </Card>

        <Card title="Time to first token">
          {ttft ? <Bars view={ttft} /> : <p className="rep-empty">Not available yet.</p>}
          {ttft ? <p className="muted small">p50 {formatSeconds(ttft.quantiles.p50)} · p95 {formatSeconds(ttft.quantiles.p95)}</p> : null}
        </Card>

        <Card title="Time per output token">
          {tpot ? <Bars view={tpot} /> : <p className="rep-empty">Not available yet.</p>}
          {tpot ? <p className="muted small">p50 {formatSeconds(tpot.quantiles.p50)} · p95 {formatSeconds(tpot.quantiles.p95)}</p> : null}
        </Card>

        <Card title="Requests">
          {requests ? (
            <table className="rep-table">
              <tbody>
                {Object.entries(requests.outcomes).map(([name, value]) => (
                  <tr key={name}>
                    <td>{OUTCOME_LABELS[name] ?? name}</td>
                    <td>{value}</td>
                  </tr>
                ))}
                <tr>
                  <td>attempted in total</td>
                  <td>{requests.attempted}</td>
                </tr>
              </tbody>
            </table>
          ) : (
            <p className="rep-empty">Not available yet.</p>
          )}
          {throughput ? (
            <p className="muted small">
              {throughput.steps} scheduler steps · mean batch {throughput.batch_size_mean?.toFixed(1) ?? "—"} · max{" "}
              {throughput.batch_size_max ?? "—"} · {throughput.preemptions} preemptions
            </p>
          ) : null}
        </Card>

        <Card title="Refusals">
          {rejections ? (
            <table className="rep-table">
              <tbody>
                {Object.entries(rejections.by_reason).map(([reason, value]) => (
                  <tr key={reason}>
                    <td>{REJECT_LABELS[reason] ?? reason}</td>
                    <td>{value}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="rep-empty">Not available yet.</p>
          )}
        </Card>

        <Card title="Errors and breaker">
          {errors ? (
            <table className="rep-table">
              <tbody>
                {Object.entries(errors.by_kind).map(([kind, value]) => {
                  // Older engines do not send measured_kinds; then every kind is shown as counted.
                  const measured = errors.measured_kinds ?? Object.keys(errors.by_kind);
                  return (
                    <tr key={kind}>
                      <td>{kind}</td>
                      <td>{measured.includes(kind) ? value : "not measured"}</td>
                    </tr>
                  );
                })}
                <tr>
                  <td>retries</td>
                  <td>{errors.retries}</td>
                </tr>
              </tbody>
            </table>
          ) : (
            <p className="rep-empty">Not available yet.</p>
          )}
          {breaker ? (
            <p className="muted small">
              Breaker {breaker.state.replace("_", " ")} · opened {breaker.opened_count} time(s)
            </p>
          ) : null}
        </Card>

        <Card title="Capacity">
          {capacity ? (
            <>
              <p>
                KV blocks: {capacity.kv.active} active, {capacity.kv.cached} cached, {capacity.kv.free} free of{" "}
                {capacity.kv.total}
              </p>
              <div className="rep-kv" aria-label="KV block usage">
                <span
                  className="rep-kv-active"
                  style={{ width: `${(capacity.kv.active / Math.max(capacity.kv.total, 1)) * 100}%` }}
                />
                <span
                  className="rep-kv-cached"
                  style={{ width: `${(capacity.kv.cached / Math.max(capacity.kv.total, 1)) * 100}%` }}
                />
              </div>
              <p className="muted small">
                Queue {capacity.queue_depth} · active requests {capacity.active_requests} · fragmentation{" "}
                {formatPercent(capacity.kv.fragmentation)}
              </p>
            </>
          ) : (
            <p className="rep-empty">Not available yet.</p>
          )}
        </Card>
      </section>
    </main>
  );
}
