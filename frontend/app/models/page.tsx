"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { type SystemStatus, fetchStatus, seconds } from "@/lib/status";
import {
  type Catalog,
  type CatalogModel,
  deleteModel,
  fetchCatalog,
  formatBytes,
  percentOf,
  startJob,
} from "@/lib/catalog";

const POLL_MS = 1000;

function Badge({ ok }: { ok: boolean }) {
  return <span className={ok ? "badge ok" : "badge warn"}>{ok ? "reachable" : "unreachable"}</span>;
}

export default function ModelsPage() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [custom, setCustom] = useState("");
  const [pending, setPending] = useState<string | null>(null);
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);

  const refresh = useCallback(async () => {
    try {
      setCatalog(await fetchCatalog());
      setStatus(await fetchStatus().catch(() => null));
      setError(null);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "could not load the catalog");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Poll once a second while something is downloading or switching; idle pages make no requests.
  const active = Boolean(catalog?.loading) || (catalog?.models.some((m) => m.download) ?? false);
  useEffect(() => {
    if (!active) return;
    timer.current = setInterval(() => void refresh(), POLL_MS);
    return () => {
      if (timer.current) clearInterval(timer.current);
    };
  }, [active, refresh]);

  async function act(kind: "download" | "load", modelId: string) {
    setNotice(null);
    setPending(modelId);
    try {
      await startJob(kind, modelId);
      setNotice(kind === "download" ? `Download started: ${modelId}` : `Switching to ${modelId}…`);
      await refresh();
    } catch (problem) {
      setNotice(problem instanceof Error ? problem.message : "the request failed");
    } finally {
      setPending(null);
    }
  }

  async function remove(model: CatalogModel) {
    const sizeNote = model.download ? "" : " It frees the space on disk.";
    if (!window.confirm(`Delete ${model.id} from disk?${sizeNote} You can download it again later.`)) return;
    setNotice(null);
    setPending(model.id);
    try {
      const result = await deleteModel(model.id);
      setNotice(`Deleted ${result.model_id}, freed ${formatBytes(result.freed_bytes)}.`);
      await refresh();
    } catch (problem) {
      setNotice(problem instanceof Error ? problem.message : "the delete failed");
    } finally {
      setPending(null);
    }
  }

  // Switching is blocked only while a switch is running. Downloads never block it.
  const switching = Boolean(catalog?.loading);

  function statusCell(model: CatalogModel) {
    if (model.download) {
      const percent = percentOf(model.download);
      const total = model.download.total_bytes;
      const done = formatBytes(model.download.downloaded_bytes);
      return (
        <div className="progress-cell">
          <div className="progress-line">
            <strong>{percent === null ? "downloading" : `${percent}%`}</strong>
            <span className="muted">
              {total ? `${done} of ${formatBytes(total)}` : `${done} so far`}
            </span>
          </div>
          <progress
            className="progress-bar"
            aria-label={`Download progress for ${model.id}`}
            max={100}
            value={percent ?? undefined}
          />
        </div>
      );
    }
    if (model.active) return <span className="badge ok">loaded</span>;
    if (model.installed) return <span className="badge">downloaded</span>;
    return <span className="muted">not downloaded</span>;
  }

  return (
    <main>
      <p>
        <Link href="/">← Console</Link>
      </p>
      <h1>Models</h1>
      <p className="status">
        Downloads come from the Hugging Face Hub. Switching loads a model into the running engine; one model runs
        at a time. Active model: <strong>{catalog?.active ?? "…"}</strong>
        {switching ? <span className="badge warn">switching to {catalog?.loading}…</span> : null}
      </p>
      {catalog?.last_error ? <div className="error" role="alert">Last switch failed: {catalog.last_error}</div> : null}
      {error ? <div className="error" role="alert">{error}</div> : null}
      {notice ? <div className="status" role="status">{notice}</div> : null}

      {status ? (
        <section className="status-panel" aria-label="Service status">
          <h2>Service status</h2>
          <dl className="status-grid">
            <dt>State database</dt>
            <dd>
              {status.state_db.backend} <Badge ok={status.state_db.reachable} />
            </dd>
            <dt>Cache</dt>
            <dd>
              {status.cache.enabled ? <>redis <Badge ok={status.cache.reachable} /></> : "off (optional)"}
            </dd>
            <dt>Free disk for models</dt>
            <dd>{status.disk ? formatBytes(status.disk.free_bytes) : "unknown"}</dd>
            <dt>Last switch</dt>
            <dd>
              {status.last_switch ? (
                <>
                  <code>{status.last_switch.model_id}</code> — release {seconds(status.last_switch.release)}, build{" "}
                  {seconds(status.last_switch.build)}, install {seconds(status.last_switch.install)}
                </>
              ) : (
                "none yet"
              )}
            </dd>
          </dl>
          {status.recent_jobs.length > 0 ? (
            <table className="models jobs">
              <thead>
                <tr>
                  <th>When</th>
                  <th>Job</th>
                  <th>Model</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {status.recent_jobs.map((job) => (
                  <tr key={job.id}>
                    <td>{new Date(job.created * 1000).toLocaleTimeString()}</td>
                    <td>{job.kind}</td>
                    <td>
                      <code>{job.model_id}</code>
                    </td>
                    <td>
                      {job.status === "running" && job.progress !== null
                        ? `${Math.floor(job.progress * 100)}%`
                        : job.status}
                      {job.error ? <span className="error"> {job.error}</span> : null}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
        </section>
      ) : null}

      <div className="table-wrap">
        <table className="models">
          <thead>
            <tr>
              <th>Model</th>
              <th>Params (B)</th>
              <th>Type</th>
              <th>Status</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {(catalog?.models ?? []).map((model) => (
              <tr key={model.id}>
                <td>
                  <code>{model.id}</code>
                  {model.tested ? <span className="badge">tested</span> : null}
                  {model.gated ? <span className="badge warn">gated: needs HF_TOKEN</span> : null}
                  {model.note ? <div className="muted small">{model.note}</div> : null}
                </td>
                <td>{model.params_billion}</td>
                <td>{model.chat ? "chat" : "base"}</td>
                <td className="status-cell">{statusCell(model)}</td>
                <td className="actions-cell">
                  {!model.installed && !model.download ? (
                    <button
                      type="button"
                      className="secondary"
                      disabled={pending === model.id}
                      onClick={() => void act("download", model.id)}
                    >
                      Download
                    </button>
                  ) : null}
                  {model.installed && !model.active ? (
                    <button
                      type="button"
                      disabled={switching || pending === model.id || model.download !== null}
                      onClick={() => void act("load", model.id)}
                      title={model.download ? "finish the download first" : "load this model into the engine"}
                    >
                      Load
                    </button>
                  ) : null}
                  {model.installed && !model.active && !model.download ? (
                    <button
                      type="button"
                      className="danger"
                      disabled={switching || pending === model.id}
                      onClick={() => void remove(model)}
                    >
                      Delete
                    </button>
                  ) : null}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h2>Other Hub model</h2>
      <p className="status">Any text-generation repo on the Hub with a supported architecture, such as Llama, Qwen2, Qwen3, Mistral or Phi-3.</p>
      <div className="actions">
        <input
          aria-label="Hub model id"
          placeholder="owner/model-name"
          value={custom}
          onChange={(event) => setCustom(event.target.value)}
        />
        <button type="button" className="secondary" disabled={custom.trim() === ""} onClick={() => void act("download", custom.trim())}>
          Download
        </button>
        <button type="button" disabled={switching || custom.trim() === ""} onClick={() => void act("load", custom.trim())}>
          Load
        </button>
      </div>
    </main>
  );
}
