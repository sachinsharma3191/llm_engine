"use client";

import Link from "next/link";
import { useCallback, useEffect, useReducer, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { ApiClientError, type GenerationParams, generate, listModels, type ModelInfo } from "@/lib/client";
import { generationReducer, initialState, isBusy, type Status } from "@/lib/generation-state";
import { validateInputs } from "@/lib/validation";

const STATUS_TEXT: Record<Status, string> = {
  idle: "Ready",
  loading: "Waiting for the first token…",
  streaming: "Streaming…",
  done: "Finished",
  error: "Failed",
  cancelled: "Cancelled — partial output kept",
};

export default function Page() {
  const [state, dispatch] = useReducer(generationReducer, initialState);
  const [prompt, setPrompt] = useState("");
  const [model, setModel] = useState("");
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelError, setModelError] = useState<string | null>(null);
  const [maxTokens, setMaxTokens] = useState(64);
  const [temperature, setTemperature] = useState(0);
  const [topP, setTopP] = useState(1);
  const [topK, setTopK] = useState(0);
  const [seed, setSeed] = useState("");
  const controller = useRef<AbortController | null>(null);
  const busy = isBusy(state.status);

  useEffect(() => {
    let active = true;
    listModels()
      .then((ids) => {
        if (!active) return;
        setModels(ids);
        setModel(ids[0]?.id ?? "");
      })
      .catch((error: unknown) => {
        if (active) setModelError(error instanceof Error ? error.message : "could not load models");
      });
    return () => {
      active = false;
    };
  }, []);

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

  const chat = models.find((m) => m.id === model)?.chatTemplate === true;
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
    dispatch({ type: "start" });
    try {
      await generate(params, {
        signal: abort.signal,
        chat,
        onEvent: (event) => {
          if (event.type === "token") {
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
      if (controller.current === abort) controller.current = null;
    }
  }, [busy, prompt, maxTokens, temperature, topP, topK, model, seed, chat]);

  const onPromptKey = (event: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      void submit();
    }
  };

  const emptyFinish = state.status === "done" && state.text === "";

  return (
    <main>
      <h1>Inference console</h1>
      <p>
        <Link href="/models">Models: browse, download and switch →</Link>
      </p>

      <label htmlFor="prompt">Prompt</label>
      <textarea
        id="prompt"
        value={prompt}
        onChange={(event) => setPrompt(event.target.value)}
        onKeyDown={onPromptKey}
        placeholder="Write a prompt. Press Ctrl+Enter (Cmd+Enter) to generate."
        disabled={busy}
      />

      <div className="controls">
        <div>
          <label htmlFor="model">Model</label>
          <select id="model" value={model} onChange={(event) => setModel(event.target.value)} disabled={busy || models.length === 0}>
            {models.length === 0 ? <option value="">{modelError ? "unavailable" : "loading…"}</option> : null}
            {models.map((info) => (
              <option key={info.id} value={info.id}>
                {info.id}
                {info.chatTemplate ? " (chat)" : ""}
              </option>
            ))}
          </select>
          {modelError ? <div className="error" role="alert">{modelError}</div> : null}
        </div>
        <div>
          <label htmlFor="max-tokens">Max tokens</label>
          <input id="max-tokens" type="number" min={1} max={4096} value={maxTokens} onChange={(event) => setMaxTokens(Number(event.target.value))} disabled={busy} />
        </div>
        <div>
          <label htmlFor="temperature">Temperature</label>
          <input id="temperature" type="number" min={0} max={2} step={0.1} value={temperature} onChange={(event) => setTemperature(Number(event.target.value))} disabled={busy} />
        </div>
        <div>
          <label htmlFor="top-p">Top-p</label>
          <input id="top-p" type="number" min={0.01} max={1} step={0.05} value={topP} onChange={(event) => setTopP(Number(event.target.value))} disabled={busy} />
        </div>
        <div>
          <label htmlFor="top-k">Top-k</label>
          <input id="top-k" type="number" min={0} max={1000} value={topK} onChange={(event) => setTopK(Number(event.target.value))} disabled={busy} />
        </div>
        <div>
          <label htmlFor="seed">Seed (optional)</label>
          <input id="seed" type="number" min={0} value={seed} onChange={(event) => setSeed(event.target.value)} disabled={busy} />
        </div>
      </div>

      <div className="actions">
        <button type="button" onClick={() => void submit()} disabled={busy || problem !== null}>
          Generate
        </button>
        <button type="button" className="secondary" onClick={cancel} disabled={!busy}>
          Cancel (Esc)
        </button>
      </div>

      {problem && prompt.trim() !== "" ? <div className="error">{problem}</div> : null}

      <div className="status" role="status" aria-live="polite">
        {STATUS_TEXT[state.status]}
        {state.finishReason ? ` · finish reason: ${state.finishReason}` : ""}
        {emptyFinish ? " · the model produced no text" : ""}
      </div>
      {state.error ? (
        <div className="error" role="alert">
          {state.error}
        </div>
      ) : null}

      {/* Output is rendered as text nodes only. Model output is never parsed as HTML. */}
      <section className="output" aria-label="Output" aria-live="off">
        {state.text}
      </section>
    </main>
  );
}
