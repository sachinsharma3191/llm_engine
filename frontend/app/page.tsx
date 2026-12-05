"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { Markdown } from "@/components/Markdown";
import { type CatalogModel, fetchCatalog, jobStatus, startJob } from "@/lib/catalog";
import { generate } from "@/lib/client";
import { validateInputs } from "@/lib/validation";
import {
  type ChatTurn,
  type Message,
  type Thread,
  activeThread,
  addMessage,
  appendText,
  createThread,
  historyFor,
  loadThreads,
  removeThread,
  saveThreads,
  setStatus,
  sortThreads,
  truncateAt,
} from "@/lib/threads";

const SUGGESTIONS = [
  "Teach me TypeScript basics with a short example",
  "Explain Zig's comptime in simple terms",
  "Compare Zig and Rust for systems code",
];

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

const CONTINUE_PROMPT = "Continue from exactly where you stopped.";

function lastAssistantIdOf(thread: Thread): string | null {
  for (let i = thread.messages.length - 1; i >= 0; i -= 1) {
    if (thread.messages[i].role === "assistant") return thread.messages[i].id;
  }
  return null;
}

export default function Page() {
  const [threads, setThreads] = useState<Thread[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [hydrated, setHydrated] = useState(false);
  const threadsRef = useRef<Thread[]>([]);
  const [draft, setDraft] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const [runningId, setRunningId] = useState<string | null>(null);
  const [runningThreadId, setRunningThreadId] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const [catalog, setCatalog] = useState<CatalogModel[]>([]);
  const [activeModelId, setActiveModelId] = useState<string | null>(null);
  const activeRef = useRef<string | null>(null);
  const [model, setModel] = useState("");
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelError, setModelError] = useState<string | null>(null);
  const [loadingModel, setLoadingModel] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  // The engine replies up to 1024 tokens. Defaulting to that keeps answers from being cut off.
  const [maxTokens, setMaxTokens] = useState(1024);
  const [temperature, setTemperature] = useState(0.7);

  /** Keeps the latest threads in a ref, so streams and handlers never read stale state. */
  const commit = useCallback((next: Thread[]) => {
    threadsRef.current = next;
    setThreads(next);
  }, []);

  // Restore saved threads once, on the client only.
  useEffect(() => {
    let saved: Thread[] = [];
    try {
      saved = loadThreads(window.localStorage);
    } catch {
      saved = [];
    }
    const initial = saved.length > 0 ? saved : [createThread("")];
    threadsRef.current = initial;
    setThreads(initial);
    setActiveId(sortThreads(initial)[0].id);
    setHydrated(true);
  }, []);

  useEffect(() => {
    if (!hydrated) return;
    const timer = setTimeout(() => {
      try {
        saveThreads(window.localStorage, threadsRef.current);
      } catch {
        // Storage can be unavailable; the conversation still works in memory.
      }
    }, 300);
    return () => clearTimeout(timer);
  }, [threads, hydrated]);

  const loadModels = useCallback(async () => {
    setModelsLoading(true);
    setModelError(null);
    let lastError = "could not load models";
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const data = await fetchCatalog();
        // When the engine loads a different model, follow it. Otherwise keep the user's pick.
        const previous = activeRef.current;
        activeRef.current = data.active;
        setCatalog(data.models);
        setActiveModelId(data.active);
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
    const onFocus = () => void loadModels();
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [loadModels]);

  const selected = catalog.find((m) => m.id === model) ?? null;
  const selectedReady = selected !== null && selected.installed && selected.id === activeModelId && selected.chat;
  const thread = activeThread(threads, activeId);
  const running = runningId !== null;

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

  /** Streams one answer into a new assistant message, from the given history. */
  const runAnswer = useCallback(
    async (threadId: string, history: ChatTurn[]) => {
      const placeholder = addMessage(threadsRef.current, threadId, "assistant", "", "streaming");
      const messageId = placeholder.messageId;
      commit(placeholder.threads);
      const abort = new AbortController();
      controller.current = abort;
      setRunningId(messageId);
      setRunningThreadId(threadId);
      let failure: string | null = null;
      let finishReason: string | null = null;
      const lastUser = [...history].reverse().find((turn) => turn.role === "user")?.content ?? "";
      try {
        await generate(
          {
            prompt: lastUser,
            messages: history,
            max_tokens: maxTokens,
            temperature,
            top_p: 1,
            top_k: 0,
            model,
          },
          {
            signal: abort.signal,
            chat: true,
            onEvent: (event) => {
              if (event.type === "token") {
                commit(appendText(threadsRef.current, threadId, messageId, event.text));
              } else if (event.type === "finish") {
                finishReason = event.reason;
              } else if (event.type === "error") {
                failure = event.message;
              }
            },
          },
        );
        if (abort.signal.aborted) {
          commit(setStatus(threadsRef.current, threadId, messageId, "cancelled"));
        } else if (failure !== null) {
          commit(setStatus(threadsRef.current, threadId, messageId, "error", failure));
        } else if (finishReason === "length") {
          commit(setStatus(threadsRef.current, threadId, messageId, "truncated"));
        } else {
          commit(setStatus(threadsRef.current, threadId, messageId, "done"));
        }
      } catch (error) {
        if (abort.signal.aborted) {
          commit(setStatus(threadsRef.current, threadId, messageId, "cancelled"));
        } else {
          const message = error instanceof Error ? error.message : "unexpected failure";
          commit(setStatus(threadsRef.current, threadId, messageId, "error", message));
        }
      } finally {
        if (controller.current === abort) controller.current = null;
        setRunningId(null);
        setRunningThreadId(null);
      }
    },
    [commit, maxTokens, temperature, model],
  );

  const send = useCallback(
    (text: string) => {
      const trimmed = text.trim();
      if (trimmed === "" || running || !selectedReady || thread === null) return;
      const invalid = validateInputs({ prompt: trimmed, maxTokens, temperature, topP: 1, topK: 0, seed: "" });
      if (invalid) {
        setNotice(invalid);
        return;
      }
      setNotice(null);
      setDraft("");
      followRef.current = true;
      const added = addMessage(threadsRef.current, thread.id, "user", trimmed);
      commit(added.threads);
      const history = historyFor(activeThread(threadsRef.current, thread.id) as Thread);
      void runAnswer(thread.id, history);
    },
    [running, selectedReady, thread, maxTokens, temperature, commit, runAnswer],
  );

  const regenerate = useCallback(
    (message: Message) => {
      if (running || thread === null || !selectedReady) return;
      const cut = truncateAt(threadsRef.current, thread.id, message.id);
      commit(cut);
      const history = historyFor(activeThread(cut, thread.id) as Thread);
      if (history.length === 0) return;
      void runAnswer(thread.id, history);
    },
    [running, thread, selectedReady, commit, runAnswer],
  );

  const continueReply = useCallback(
    (message: Message) => {
      if (running || thread === null || !selectedReady) return;
      if (lastAssistantIdOf(thread) !== message.id) return;
      const added = addMessage(threadsRef.current, thread.id, "user", CONTINUE_PROMPT);
      commit(added.threads);
      const history = historyFor(activeThread(threadsRef.current, thread.id) as Thread);
      void runAnswer(thread.id, history);
    },
    [running, thread, selectedReady, commit, runAnswer],
  );

  const stop = useCallback(() => {
    controller.current?.abort();
  }, []);

  useEffect(() => {
    if (!running) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") stop();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [running, stop]);

  const newChat = useCallback(() => {
    const next = createThread(model);
    commit([next, ...threadsRef.current]);
    setActiveId(next.id);
    setDraft("");
    setNotice(null);
  }, [commit, model]);

  const deleteChat = useCallback(
    (id: string) => {
      if (running && thread?.id === id) return;
      const remaining = removeThread(threadsRef.current, id);
      if (remaining.length === 0) {
        const fresh = createThread(model);
        commit([fresh]);
        setActiveId(fresh.id);
        return;
      }
      commit(remaining);
      if (activeId === id) setActiveId(sortThreads(remaining)[0].id);
    },
    [activeId, commit, model, running, thread],
  );

  const copyMessage = async (message: Message) => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopiedId(message.id);
      setTimeout(() => setCopiedId((current) => (current === message.id ? null : current)), 1500);
    } catch {
      setCopiedId(null);
    }
  };

  // Follow the reply only while the reader is at the bottom. Scrolling up stops the
  // follow, so the page can be read while an answer streams.
  const listRef = useRef<HTMLDivElement | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);
  const followRef = useRef(true);
  const [behind, setBehind] = useState(false);
  const messageCount = thread?.messages.length ?? 0;
  const lastContent = thread?.messages[messageCount - 1]?.content ?? "";

  const onListScroll = () => {
    const list = listRef.current;
    if (!list) return;
    const distance = list.scrollHeight - list.scrollTop - list.clientHeight;
    followRef.current = distance < 80;
    setBehind(!followRef.current);
  };

  const jumpToLatest = () => {
    followRef.current = true;
    setBehind(false);
    endRef.current?.scrollIntoView?.({ block: "end" });
  };

  useEffect(() => {
    if (followRef.current) endRef.current?.scrollIntoView?.({ block: "end" });
  }, [messageCount, lastContent]);

  // A new chat, or a message the reader just sent, always starts at the bottom.
  useEffect(() => {
    followRef.current = true;
    setBehind(false);
  }, [activeId]);

  const onComposerKey = (event: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      send(draft);
    }
  };

  const lastAssistantId = useMemo(() => {
    const list = thread?.messages ?? [];
    for (let i = list.length - 1; i >= 0; i -= 1) if (list[i].role === "assistant") return list[i].id;
    return null;
  }, [thread]);

  const composerHint = !selected
    ? "Choose a model to start."
    : !selected.chat
      ? "This is a base model. Pick a chat model to hold a conversation."
      : !selected.installed
        ? "This model is not downloaded yet. Download it on the Models page."
        : selected.id !== activeModelId
          ? "This model is downloaded but not loaded. Load it to chat."
          : null;

  const statusText = running ? "Answering" : selectedReady ? "Ready" : "Not ready";

  return (
    <div className="chat-app">
      <aside className="chat-sidebar" aria-label="Chats">
        <div className="sidebar-top">
          <button type="button" className="new-chat" onClick={newChat}>
            + New chat
          </button>
        </div>
        <nav className="thread-list">
          {sortThreads(threads).map((item) => (
            <div key={item.id} className={`thread-row${item.id === activeId ? " current" : ""}`}>
              <button
                type="button"
                className="thread-open"
                aria-current={item.id === activeId ? "true" : undefined}
                onClick={() => {
                  setActiveId(item.id);
                  setDraft("");
                  setNotice(null);
                }}
              >
                {item.title}
              </button>
              <button
                type="button"
                className="thread-delete"
                aria-label={`Delete chat: ${item.title}`}
                onClick={() => deleteChat(item.id)}
                disabled={running && item.id === activeId}
              >
                ×
              </button>
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <Link href="/models">Models</Link>
        </div>
      </aside>

      <section className="chat-main">
        <header className="chat-top">
          <div className="model-picker">
            <label htmlFor="model">Model</label>
            <select id="model" value={model} onChange={(event) => setModel(event.target.value)} disabled={catalog.length === 0}>
              {catalog.length === 0 ? <option value="">{modelsLoading ? "loading…" : "unavailable"}</option> : null}
              {catalog.map((info) => {
                const tag = info.id === activeModelId ? "loaded" : info.installed ? "downloaded" : "not downloaded";
                const base = info.chat ? "" : " (base)";
                return (
                  <option key={info.id} value={info.id} disabled={!info.installed || !info.chat}>
                    {info.id}
                    {base} · {tag}
                  </option>
                );
              })}
            </select>
            {selected && selected.installed && selected.chat && selected.id !== activeModelId ? (
              <button type="button" className="small-button" onClick={() => void useModel(selected.id)} disabled={loadingModel !== null || running}>
                {loadingModel === selected.id ? "Loading…" : "Load"}
              </button>
            ) : null}
          </div>
          <div className="top-right">
            <span role="status" aria-live="polite" className={`pill pill-${running ? "streaming" : selectedReady ? "done" : "idle"}`}>
              {statusText}
            </span>
            <details className="settings-menu">
              <summary>Settings</summary>
              <div className="settings-body">
                <div>
                  <label htmlFor="max-tokens">Max tokens</label>
                  <input id="max-tokens" type="number" min={1} max={1024} value={maxTokens} onChange={(event) => setMaxTokens(Number(event.target.value))} />
                </div>
                <div>
                  <label htmlFor="temperature">Temperature</label>
                  <input id="temperature" type="number" min={0} max={2} step={0.1} value={temperature} onChange={(event) => setTemperature(Number(event.target.value))} />
                </div>
              </div>
            </details>
          </div>
        </header>

        {modelError ? (
          <div className="banner error" role="alert">
            {modelError}{" "}
            <button type="button" className="secondary small-button" onClick={() => void loadModels()}>
              Retry
            </button>
          </div>
        ) : null}
        {loadError ? (
          <div className="banner error" role="alert">
            {loadError}
          </div>
        ) : null}

        {running && runningThreadId !== null && runningThreadId !== activeId ? (
          <div className="banner notice" role="status">
            <span>
              Answering in “{threads.find((t) => t.id === runningThreadId)?.title ?? "another chat"}”.
            </span>
            <button type="button" className="secondary small-button" onClick={() => setActiveId(runningThreadId)}>
              Open chat
            </button>
          </div>
        ) : null}

        <div className="messages-wrap">
        <div className="messages" aria-label="Conversation" ref={listRef} onScroll={onListScroll}>
          {thread && thread.messages.length === 0 ? (
            <div className="empty-state">
              <h1>What would you like to explore?</h1>
              <p className="muted">Ask a question. The model answers from the conversation so far.</p>
              <div className="suggestions">
                {SUGGESTIONS.map((text) => (
                  <button key={text} type="button" className="suggestion" onClick={() => setDraft(text)} disabled={running}>
                    {text}
                  </button>
                ))}
              </div>
            </div>
          ) : null}

          {thread?.messages.map((message) => (
            <article key={message.id} className={`msg msg-${message.role}`} data-status={message.status}>
              <div className="msg-role">{message.role === "user" ? "You" : "Assistant"}</div>
              <div className="msg-body">
                {message.role === "user" ? (
                  <div className="user-text">{message.content}</div>
                ) : message.content === "" && message.status === "streaming" ? (
                  <div className="thinking" aria-label="Thinking">
                    <span />
                    <span />
                    <span />
                  </div>
                ) : (
                  <div className={message.status === "streaming" ? "assistant-text streaming" : "assistant-text"}>
                    <Markdown source={message.content} />
                  </div>
                )}
                {message.status === "done" && message.role === "assistant" && message.content.trim() === "" ? (
                  <div className="muted small">The model produced no text.</div>
                ) : null}
                {message.status === "cancelled" ? <div className="muted small">Stopped. Partial reply kept.</div> : null}
                {message.status === "truncated" ? (
                  <div className="notice small" role="status">
                    Cut off at the {maxTokens}-token limit, so this reply is incomplete.
                    {message.id === lastAssistantId && !running && selectedReady ? (
                      <button type="button" className="secondary small-button" onClick={() => continueReply(message)}>
                        Continue
                      </button>
                    ) : null}
                  </div>
                ) : null}
                {message.status === "error" ? (
                  <div className="error" role="alert">
                    {message.error ?? "generation failed"}
                  </div>
                ) : null}
                <div className="msg-actions">
                  {message.role === "assistant" && message.content !== "" && message.status !== "streaming" ? (
                    <button type="button" className="ghost small-button" onClick={() => void copyMessage(message)}>
                      {copiedId === message.id ? "Copied" : "Copy"}
                    </button>
                  ) : null}
                  {message.role === "assistant" && message.id === lastAssistantId && !running && selectedReady ? (
                    <button type="button" className="ghost small-button" onClick={() => regenerate(message)}>
                      Regenerate
                    </button>
                  ) : null}
                </div>
              </div>
            </article>
          ))}
          <div ref={endRef} />
        </div>
        {behind ? (
          <button type="button" className="jump-latest secondary small-button" onClick={jumpToLatest}>
            ↓ Latest
          </button>
        ) : null}
        </div>

        <footer className="composer">
          {notice ? <div className="error small">{notice}</div> : null}
          {composerHint ? <div className="muted small composer-hint">{composerHint}</div> : null}
          <div className="composer-box">
            <textarea
              id="prompt"
              aria-label="Message"
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={onComposerKey}
              placeholder={selectedReady ? "Message the model. Enter sends, Shift+Enter adds a line." : "Choose a loaded chat model to start."}
              rows={Math.min(8, Math.max(1, draft.split("\n").length))}
              disabled={!selectedReady || thread === null}
            />
            {running ? (
              <button type="button" className="secondary" onClick={stop}>
                Stop (Esc)
              </button>
            ) : (
              <button type="button" onClick={() => send(draft)} disabled={!selectedReady || draft.trim() === ""}>
                Send
              </button>
            )}
          </div>
        </footer>
      </section>
    </div>
  );
}
