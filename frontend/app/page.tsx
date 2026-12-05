"use client";

import Link from "next/link";
import { useCallback, useEffect, useReducer, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { ApiClientError, type GenerationParams, generate } from "@/lib/client";
import { type CatalogModel, fetchCatalog, jobStatus, startJob } from "@/lib/catalog";
import { generationReducer, initialState, isBusy, type Status } from "@/lib/generation-state";
import { validateInputs } from "@/lib/validation";

const STATUS_TEXT: Record<Status, string> = {
  idle: "Ready",
  loading: "Waiting for the first token",
  streaming: "Streaming",
  done: "Finished",
  error: "Failed",
  cancelled: "Cancelled — partial output kept",
};

interface RunStats {
  tokens: number;
  firstTokenMs: number | null;
  totalMs: number;
  tokensPerSecond: number | null;
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function formatSeconds(ms: number): string {
  return `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`;
}

export default function Page() {
  const [state, dispatch] = useReducer(generationReducer, initialState);
  const [prompt, setPrompt] = useState("");
  const [model, setModel] = useState("");
  const [catalog, setCatalog] = useState<CatalogModel[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelError, setModelError] = useState<string | null>(null);
  const [loadingModel, setLoadingModel] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [maxTokens, setMaxTokens] = useState(64);
  const [temperature, setTemperature] = useState(0);
  const [topP, setTopP] = useState(1);
  const [topK, setTopK] = useState(0);
  const [seed, setSeed] = useState("");
  const [stats, setStats] = useState<RunStats | null>(null);
  const [copied, setCopied] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const activeRef = useRef<string | null>(null);
  const busy = isBusy(state.status);

  // Retries a few times with backoff, so a model service still starting does not
  // leave the page stuck on "unavailable". The catalog says which models are downloaded.
  const loadModels = useCallback(async () => {
    setModelsLoading(true);
    setModelError(null);
    let lastError = "could not load models";
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const data = await fetchCatalog();
        // When the engine loads a different model, follow it, so the console never
        // sits on a model that is not the one answering. Otherwise keep the user's pick.
        const previous = activeRef.current;
        activeRef.current = data.active;
        setCatalog(data.models);
        setActiveId(data.active);
        setModel((current) => {
          if (data.active && data.active !== previous) return data.active;
          if (data.models.some((m) => m.id === current)) return current;
          return data.active ?? data.models.find((m) => m.installed)?.id ?? data.models[0]?.id ?? "";
        });
        setModelsLoading(false);
        return;
      } catch (error) {
        lastError = error instanceof Error ? error.message : lastError;
        if (attempt < 2) await sleep(500 * 2 ** attempt);
      }
    }
    setModelError(lastError);
    setModelsLoading(false);
  }, []);

  useEffect(() => {
    void loadModels();
    // Downloads happen on the Models page; refresh the list when the user returns here.
    const onFocus = () => void loadModels();
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [loadModels]);

  const selected = catalog.find((m) => m.id === model) ?? null;
  const selectedReady = selected !== null && selected.installed && selected.id === activeId;

  // Loads a downloaded model into the engine and waits for the job to finish.
  const useModel = useCallback(
    async (id: string) => {
      setLoadingModel(id);
      setLoadError(null);
      try {
        const jobId = await startJob("load", id);
        for (let poll = 0; poll < 600; poll++) {
          await sleep(1000);
          const job = await jobStatus(jobId);
          if (job.status === "failed") throw new Error(job.error ?? "the model could not be loaded");
          if (job.status === "done") break;
        }
        await loadModels();
      } catch (error) {
        setLoadError(error instanceof Error ? error.message : "the model could not be loaded");
      } finally {
        setLoadingModel(null);
      }
    },
    [loadModels],
  );

  const cancel = useCallback(() => {
    if (controller.current) {
      controller.current.abort();
      controller.current = null;
    }
    dispatch({ type: "cancel" });
  }, []);

  // Escape cancels a running generation from anywhere on the page.
  useEffect(() => {
    if (!busy) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") cancel();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [busy, cancel]);

  const chat = selected?.chat === true;
  const problem = validateInputs({ prompt, maxTokens, temperature, topP, topK, seed });

  const submit = useCallback(async () => {
    if (busy) return;
    const invalid = validateInputs({ prompt, maxTokens, temperature, topP, topK, seed });
    if (invalid) {
      dispatch({ type: "error", message: invalid });
      return;
    }
    const params: GenerationParams = {
      prompt,
      max_tokens: maxTokens,
      temperature,
      top_p: topP,
      top_k: topK,
      ...(model ? { model } : {}),
      ...(seed.trim() !== "" ? { seed: Number(seed) } : {}),
    };
    const abort = new AbortController();
    controller.current = abort;
    const run = { started: performance.now(), firstAt: null as number | null, count: 0 };
    setStats(null);
    setCopied(false);
    dispatch({ type: "start" });
    try {
      await generate(params, {
        signal: abort.signal,
        chat,
        onEvent: (event) => {
          if (event.type === "token") {
            if (run.firstAt === null) run.firstAt = performance.now();
            run.count += 1;
            dispatch({ type: "token", text: event.text });
          } else if (event.type === "finish") dispatch({ type: "finish", reason: event.reason });
          else if (event.type === "error") dispatch({ type: "error", message: event.message });
          else dispatch({ type: "done" });
        },
      });
      if (!abort.signal.aborted) dispatch({ type: "done" });
    } catch (error) {
      if (abort.signal.aborted) dispatch({ type: "cancel" });
      else if (error instanceof ApiClientError) dispatch({ type: "error", message: error.message });
      else dispatch({ type: "error", message: error instanceof Error ? error.message : "unexpected failure" });
    } finally {
      const end = performance.now();
      if (run.count > 0) {
        const firstAt = run.firstAt;
        setStats({
          tokens: run.count,
          firstTokenMs: firstAt === null ? null : firstAt - run.started,
          totalMs: end - run.started,
          tokensPerSecond:
            firstAt !== null && end > firstAt && run.count > 1
              ? (run.count - 1) / ((end - firstAt) / 1000)
              : null,
        });
      }
      if (controller.current === abort) controller.current = null;
    }
  }, [busy, prompt, maxTokens, temperature, topP, topK, model, seed, chat]);

  const onPromptKey = (event: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      void submit();
    }
  };

  const copyOutput = async () => {
    try {
      await navigator.clipboard.writeText(state.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };

  const emptyFinish = state.status === "done" && state.text === "";
  const generateDisabled = busy || problem !== null || modelsLoading || !selectedReady;

  return (
    <div className="console">
      <header className="console-head">
        <div>
          <h1>Inference console</h1>
          <p className="muted">Generate text from the local engine. Tokens stream as they are produced.</p>
        </div>
        <Link className="link-button" href="/models">
          Models
        </Link>
      </header>

      <div className="console-grid">
        <div className="stack">
          <section className="card">
            <label htmlFor="prompt">Prompt</label>
            <textarea
              id="prompt"
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              onKeyDown={onPromptKey}
              placeholder="Write a prompt. Press Ctrl+Enter (Cmd+Enter) to generate."
              disabled={busy}
            />
            <div className="actions">
              <button type="button" onClick={() => void submit()} disabled={generateDisabled}>
                Generate
              </button>
              <button type="button" className="secondary" onClick={cancel} disabled={!busy}>
                Cancel (Esc)
              </button>
            </div>
            {problem && prompt.trim() !== "" ? <div className="error">{problem}</div> : null}
          </section>

          <section className="card output-card">
            <div className="toolbar">
              <div role="status" aria-live="polite" className={`pill pill-${state.status}`}>
                {STATUS_TEXT[state.status]}
                {state.finishReason ? ` · finish reason: ${state.finishReason}` : ""}
                {emptyFinish ? " · the model produced no text" : ""}
              </div>
              <button
                type="button"
                className="secondary small-button"
                onClick={() => void copyOutput()}
                disabled={state.text === ""}
              >
                {copied ? "Copied" : "Copy"}
              </button>
            </div>

            {state.error ? (
              <div className="error" role="alert">
                {state.error}
              </div>
            ) : null}

            {/* Output is rendered as text nodes only. Model output is never parsed as HTML. */}
            <section
              className={`output${state.status === "streaming" ? " streaming" : ""}`}
              aria-label="Output"
              aria-live="off"
              data-empty={state.text === "" ? "true" : "false"}
              data-placeholder="The output appears here as tokens arrive."
            >
              {state.text}
            </section>

            {stats ? (
              <div className="metrics" aria-label="Run metrics">
                <span>{stats.tokens} tokens</span>
                {stats.firstTokenMs !== null ? <span>first token {formatSeconds(stats.firstTokenMs)}</span> : null}
                <span>total {formatSeconds(stats.totalMs)}</span>
                {stats.tokensPerSecond !== null ? <span>{stats.tokensPerSecond.toFixed(1)} tokens/s</span> : null}
              </div>
            ) : null}
          </section>
        </div>

        <aside className="card settings">
          <div>
            <label htmlFor="model">Model</label>
            <select
              id="model"
              value={model}
              onChange={(event) => setModel(event.target.value)}
              disabled={busy || catalog.length === 0}
            >
              {catalog.length === 0 ? <option value="">{modelsLoading ? "loading…" : "unavailable"}</option> : null}
              {catalog.map((info) => {
                const ready = info.installed;
                const tag = info.id === activeId ? "loaded" : ready ? "downloaded" : "not downloaded";
                return (
                  <option key={info.id} value={info.id} disabled={!ready}>
                    {info.id}
                    {info.chat ? " (chat)" : ""} · {tag}
                  </option>
                );
              })}
            </select>
            {modelError ? (
              <div className="error" role="alert">
                {modelError}{" "}
                <button type="button" className="secondary small-button" onClick={() => void loadModels()}>
                  Retry
                </button>
              </div>
            ) : null}
            {selected ? (
              <div className="model-hint" data-state={selectedReady ? "ready" : selected.installed ? "downloaded" : "missing"}>
                {selectedReady ? (
                  <span>Ready. This model is loaded and answering requests.</span>
                ) : selected.installed ? (
                  <>
                    <span>Downloaded, but not loaded. Load it to use it (a few seconds).</span>
                    <button
                      type="button"
                      className="small-button"
                      onClick={() => void useModel(selected.id)}
                      disabled={loadingModel !== null || busy}
                    >
                      {loadingModel === selected.id ? "Loading…" : "Load this model"}
                    </button>
                  </>
                ) : (
                  <span>
                    Not downloaded. Download {selected.params_billion} B parameters first on the{" "}
                    <Link href="/models">Models page</Link>.
                  </span>
                )}
                {loadError ? <div className="error" role="alert">{loadError}</div> : null}
              </div>
            ) : null}
          </div>
          <div>
            <label htmlFor="max-tokens">Max tokens</label>
            <input
              id="max-tokens"
              type="number"
              min={1}
              max={4096}
              value={maxTokens}
              onChange={(event) => setMaxTokens(Number(event.target.value))}
              disabled={busy}
            />
          </div>
          <div>
            <label htmlFor="temperature">Temperature</label>
            <input
              id="temperature"
              type="number"
              min={0}
              max={2}
              step={0.1}
              value={temperature}
              onChange={(event) => setTemperature(Number(event.target.value))}
              disabled={busy}
            />
          </div>
          <div>
            <label htmlFor="top-p">Top-p</label>
            <input
              id="top-p"
              type="number"
              min={0.01}
              max={1}
              step={0.05}
              value={topP}
              onChange={(event) => setTopP(Number(event.target.value))}
              disabled={busy}
            />
          </div>
          <div>
            <label htmlFor="top-k">Top-k</label>
            <input
              id="top-k"
              type="number"
              min={0}
              max={1000}
              value={topK}
              onChange={(event) => setTopK(Number(event.target.value))}
              disabled={busy}
            />
          </div>
          <div>
            <label htmlFor="seed">Seed (optional)</label>
            <input
              id="seed"
              type="number"
              min={0}
              value={seed}
              onChange={(event) => setSeed(event.target.value)}
              disabled={busy}
            />
          </div>
        </aside>
      </div>
    </div>
  );
}
