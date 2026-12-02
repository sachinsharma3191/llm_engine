"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { type Catalog, type CatalogModel, fetchCatalog, jobStatus, startJob } from "@/lib/catalog";

interface Tracked {
  kind: "download" | "load";
  jobId: string;
  status: "running" | "done" | "failed";
  progress: number | null;
  error: string | null;
}

const POLL_MS = 2000;

export default function ModelsPage() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tracked, setTracked] = useState<Record<string, Tracked>>({});
  const [custom, setCustom] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);

  const refresh = useCallback(async () => {
    try {
      setCatalog(await fetchCatalog());
      setError(null);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "could not load the catalog");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Poll only while something is in flight, so an idle page makes no requests.
  const running = Object.values(tracked).some((t) => t.status === "running") || Boolean(catalog?.loading);
  useEffect(() => {
    if (!running) return;
    timer.current = setInterval(async () => {
      const pending = Object.entries(tracked).filter(([, t]) => t.status === "running");
      let finished = false;
      const next = { ...tracked };
      for (const [modelId, t] of pending) {
        try {
          const job = await jobStatus(t.jobId);
          if (job.status !== "running") {
            next[modelId] = { ...t, status: job.status, progress: job.progress, error: job.error };
            finished = true;
          }
        } catch {
          // A transient poll failure is retried on the next tick.
        }
      }
      setTracked(next);
      if (finished || (catalog && catalog.loading)) await refresh();
    }, POLL_MS);
    return () => {
      if (timer.current) clearInterval(timer.current);
    };
  }, [running, tracked, catalog, refresh]);

  async function act(kind: "download" | "load", modelId: string) {
    setNotice(null);
    try {
      const jobId = await startJob(kind, modelId);
      setTracked((prev) => ({ ...prev, [modelId]: { kind, jobId, status: "running", progress: 0, error: null } }));
      setNotice(kind === "download" ? `Downloading ${modelId}…` : `Switching to ${modelId}. Requests pause briefly.`);
    } catch (problem) {
      setNotice(problem instanceof Error ? problem.message : "the request failed");
    }
  }

  const busy = running;
  const statusOf = (model: CatalogModel): string => {
    const job = tracked[model.id];
    if (job?.status === "running") {
      if (job.kind === "download") {
        const percent = job.progress === null ? "" : ` ${Math.round(job.progress * 100)}%`;
        return `downloading…${percent}`;
      }
      return "switching…";
    }
    if (job?.status === "failed") return `failed: ${job.error ?? "unknown error"}`;
    if (model.active) return "active";
    if (model.installed) return "installed";
    return "not downloaded";
  };

  return (
    <main>
      <p>
        <Link href="/">← Console</Link>
      </p>
      <h1>Models</h1>
      <p className="status">
        Downloads come from the Hugging Face Hub. Switching loads the model into the running engine. Only one model
        runs at a time. Active model: <strong>{catalog?.active ?? "…"}</strong>
      </p>
      {catalog?.last_error ? <div className="error" role="alert">Last load failed: {catalog.last_error}</div> : null}
      {error ? <div className="error" role="alert">{error}</div> : null}
      {notice ? <div className="status" role="status">{notice}</div> : null}

      <div className="table-wrap">
        <table className="models">
          <thead>
            <tr>
              <th>Model</th>
              <th>Params (B)</th>
              <th>Type</th>
              <th>Notes</th>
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
                </td>
                <td>{model.params_billion}</td>
                <td>{model.chat ? "chat" : "base"}</td>
                <td>{model.note}</td>
                <td>{statusOf(model)}</td>
                <td className="actions-cell">
                  {!model.installed ? (
                    <button type="button" className="secondary" disabled={busy} onClick={() => void act("download", model.id)}>
                      Download
                    </button>
                  ) : null}
                  <button type="button" disabled={busy || model.active} onClick={() => void act("load", model.id)}>
                    Use
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h2>Other Hub model</h2>
      <p className="status">Any text-generation repo on the Hub that uses a supported architecture, such as Llama, Qwen2, Qwen3, Mistral or Phi-3.</p>
      <div className="actions">
        <input
          aria-label="Hub model id"
          placeholder="owner/model-name"
          value={custom}
          onChange={(event) => setCustom(event.target.value)}
        />
        <button type="button" className="secondary" disabled={busy || custom.trim() === ""} onClick={() => void act("download", custom.trim())}>
          Download
        </button>
        <button type="button" disabled={busy || custom.trim() === ""} onClick={() => void act("load", custom.trim())}>
          Use
        </button>
      </div>
    </main>
  );
}
