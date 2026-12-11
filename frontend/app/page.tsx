"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { Markdown } from "@/components/Markdown";
import { type CatalogModel, fetchCatalog, jobStatus, startJob } from "@/lib/catalog";
import { endChat, generate } from "@/lib/client";
import { CONTINUE_CHUNK, MAX_ROUNDS, estimateBudget } from "@/lib/budget";
import { validateInputs } from "@/lib/validation";
import {
  type ChatTurn,
  type Message,
  type Thread,
  activeThread,
  addMessage,
  appendText,
  clearMessages,
  createThread,
  historyFor,
  loadThreads,
  removeThread,
  saveThreads,
  setContent,
  setStatus,
  sortThreads,
  truncateAfter,
} from "@/lib/threads";

const SUGGESTIONS = [
  "Teach me TypeScript basics with a short example",
  "Explain Zig's comptime in simple terms",
  "Compare Zig and Rust for systems code",
];

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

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
  // Chats that are answering right now, each mapped to the message being written. Every
  // chat runs on its own, so starting one never waits for another.
  const [runs, setRuns] = useState<Record<string, string>>({});
  // One abort controller per chat, so stopping one chat leaves the others running.
  const controllers = useRef<Map<string, AbortController>>(new Map());
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [editing, setEditing] = useState<{ id: string; text: string } | null>(null);
  const [confirmingClear, setConfirmingClear] = useState(false);

  const [catalog, setCatalog] = useState<CatalogModel[]>([]);
  const [activeModelId, setActiveModelId] = useState<string | null>(null);
  const activeRef = useRef<string | null>(null);
  const [model, setModel] = useState("");
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelError, setModelError] = useState<string | null>(null);
  const [loadingModel, setLoadingModel] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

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
  // "running" is the open chat. Everything that touches only that chat reads this.
  const running = activeId !== null && runs[activeId] !== undefined;
  // Model changes affect every chat, so they wait until no chat is answering.
  const anyRunning = Object.keys(runs).length > 0;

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

  /**
   * Writes an answer into one assistant message. The first round uses a budget picked
   * from the question. A reply that reaches that budget is continued automatically,
   * up to MAX_ROUNDS, and each round appends to the same message.
   */
  const runAnswer = useCallback(
    async (threadId: string, history: ChatTurn[], existingId?: string) => {
      let messageId = existingId;
      if (messageId === undefined) {
        const placeholder = addMessage(threadsRef.current, threadId, "assistant", "", "streaming");
        messageId = placeholder.messageId;
        commit(placeholder.threads);
      } else {
        commit(setStatus(threadsRef.current, threadId, messageId, "streaming"));
      }
      const target = messageId;
      const abort = new AbortController();
      controllers.current.set(threadId, abort);
      const chatId = threadsRef.current.find((t) => t.id === threadId)?.chatId;
      setRuns((prev) => ({ ...prev, [threadId]: target }));
      const lastUser = [...history].reverse().find((turn) => turn.role === "user")?.content ?? "";
      const firstBudget = estimateBudget(lastUser);
      let failure: string | null = null;
      let reason: string | null = null;
      try {
        for (let round = 1; round <= MAX_ROUNDS; round += 1) {
          const current = threadsRef.current.find((t) => t.id === threadId)?.messages.find((m) => m.id === target);
          const soFar = current?.content ?? "";
          const continuing = soFar !== "";
          reason = null;
          failure = null;
          await generate(
            {
              prompt: lastUser,
              messages: history,
              chatId,
              // A continuation carries the text so far, so the model picks up mid-sentence.
              ...(continuing ? { continue_text: soFar } : {}),
              max_tokens: continuing ? CONTINUE_CHUNK : firstBudget,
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
                  commit(appendText(threadsRef.current, threadId, target, event.text));
                } else if (event.type === "finish") {
                  reason = event.reason;
                } else if (event.type === "error") {
                  failure = event.message;
                }
              },
            },
          );
          if (abort.signal.aborted || failure !== null || reason !== "length") break;
        }
        if (abort.signal.aborted) {
          commit(setStatus(threadsRef.current, threadId, target, "cancelled"));
        } else if (failure !== null) {
          commit(setStatus(threadsRef.current, threadId, target, "error", failure));
        } else if (reason === "length") {
          commit(setStatus(threadsRef.current, threadId, target, "truncated"));
        } else {
          commit(setStatus(threadsRef.current, threadId, target, "done"));
        }
      } catch (error) {
        if (abort.signal.aborted) {
          commit(setStatus(threadsRef.current, threadId, target, "cancelled"));
        } else {
          const message = error instanceof Error ? error.message : "unexpected failure";
          commit(setStatus(threadsRef.current, threadId, target, "error", message));
        }
      } finally {
        if (controllers.current.get(threadId) === abort) controllers.current.delete(threadId);
        setRuns((prev) => {
          const next = { ...prev };
          delete next[threadId];
          return next;
        });
      }
    },
    [commit, temperature, model],
  );

  const send = useCallback(
    (text: string) => {
      const trimmed = text.trim();
      if (trimmed === "" || running || !selectedReady || thread === null) return;
      const invalid = validateInputs({ prompt: trimmed, maxTokens: 1, temperature, topP: 1, topK: 0, seed: "" });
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
    [running, selectedReady, thread, temperature, commit, runAnswer],
  );

  /** Writes a new answer into the same assistant message. The thread keeps its place; later messages are dropped. */
  const regenerate = useCallback(
    (message: Message) => {
      if (running || thread === null || !selectedReady) return;
      const current = threadsRef.current.find((t) => t.id === thread.id);
      if (!current) return;
      const index = current.messages.findIndex((m) => m.id === message.id);
      if (index < 0) return;
      const before = historyFor({ ...current, messages: current.messages.slice(0, index) });
      if (before.length === 0) return;
      setEditing(null);
      commit(setContent(truncateAfter(threadsRef.current, thread.id, message.id), thread.id, message.id, "", "streaming"));
      void runAnswer(thread.id, before, message.id);
    },
    [running, thread, selectedReady, commit, runAnswer],
  );

  /**
   * Saves an edited prompt and asks again from it. The old answer and everything after the
   * prompt are dropped, because they answered the old wording.
   */
  const saveEdit = useCallback(() => {
    if (editing === null || thread === null || running) return;
    const text = editing.text.trim();
    if (text === "") return;
    const original = threadsRef.current.find((t) => t.id === thread.id)?.messages.find((m) => m.id === editing.id);
    if (original !== undefined && original.content === text) {
      // Nothing changed: leave edit mode without asking again.
      setEditing(null);
      return;
    }
    const edited = setContent(truncateAfter(threadsRef.current, thread.id, editing.id), thread.id, editing.id, text, "done");
    commit(edited);
    setEditing(null);
    const history = historyFor(activeThread(edited, thread.id) as Thread);
    void runAnswer(thread.id, history);
  }, [editing, thread, running, commit, runAnswer]);

  /** Continues a reply that stopped at the ceiling, in the same message, with no new turn. */
  const continueReply = useCallback(
    (message: Message) => {
      if (running || thread === null || !selectedReady) return;
      const current = threadsRef.current.find((t) => t.id === thread.id);
      if (!current) return;
      const index = current.messages.findIndex((m) => m.id === message.id);
      if (index < 0) return;
      const before = historyFor({ ...current, messages: current.messages.slice(0, index) });
      if (before.length === 0) return;
      void runAnswer(thread.id, before, message.id);
    },
    [running, thread, selectedReady, runAnswer],
  );

  /** Stops one chat, and only that chat: its requests are ended on the engine too. */
  const stopChat = useCallback((id: string) => {
    controllers.current.get(id)?.abort();
    const chatId = threadsRef.current.find((t) => t.id === id)?.chatId;
    if (chatId !== undefined) void endChat(chatId);
  }, []);

  const stop = useCallback(() => {
    if (activeId !== null) stopChat(activeId);
  }, [activeId, stopChat]);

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
      if (runs[id] !== undefined) return;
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
    [activeId, commit, model, runs, thread],
  );

  /** Empties the open chat. A reply still writing is stopped first, so nothing is added after the clear. */
  const clearHistory = useCallback(() => {
    if (thread === null) return;
    if (running) stop();
    commit(clearMessages(threadsRef.current, thread.id));
    setEditing(null);
    setConfirmingClear(false);
  }, [thread, running, stop, commit]);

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
                disabled={runs[item.id] !== undefined}
              >
                ×
              </button>
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <Link href="/models">Models</Link>
          <Link href="/reports">Reports</Link>
          <Link href="/admin">Admin</Link>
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
              <button type="button" className="small-button" onClick={() => void useModel(selected.id)} disabled={loadingModel !== null || anyRunning}>
                {loadingModel === selected.id ? "Loading…" : "Load"}
              </button>
            ) : null}
          </div>
          <div className="top-right">
            {confirmingClear ? (
              <span className="clear-confirm">
                <span className="small">Clear this chat’s messages?</span>
                <button type="button" className="danger small-button" onClick={clearHistory}>
                  Clear
                </button>
                <button type="button" className="secondary small-button" onClick={() => setConfirmingClear(false)}>
                  Cancel
                </button>
              </span>
            ) : (
              <button
                type="button"
                className="secondary small-button"
                onClick={() => setConfirmingClear(true)}
                disabled={thread === null || thread.messages.length === 0}
              >
                Clear history
              </button>
            )}
            <span role="status" aria-live="polite" className={`pill pill-${running ? "streaming" : selectedReady ? "done" : "idle"}`}>
              {statusText}
            </span>
            <details className="settings-menu">
              <summary>Settings</summary>
              <div className="settings-body">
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

        {Object.keys(runs)
          .filter((id) => id !== activeId)
          .map((id) => (
          <div className="banner notice" role="status" key={id}>
            <span>
              Answering in “{threads.find((t) => t.id === id)?.title ?? "another chat"}”.
            </span>
            <button type="button" className="secondary small-button" onClick={() => setActiveId(id)}>
              Open chat
            </button>
            <button type="button" className="secondary small-button" onClick={() => stopChat(id)}>
              Stop
            </button>
          </div>
          ))}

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
                {message.role === "user" && editing?.id === message.id ? (
                  <div className="reply-editor">
                    <textarea
                      aria-label="Edit prompt"
                      value={editing.text}
                      onChange={(event) => setEditing({ id: message.id, text: event.target.value })}
                      rows={Math.min(8, Math.max(2, editing.text.split("\n").length))}
                    />
                    <div className="reply-editor-actions">
                      <button type="button" onClick={saveEdit} disabled={editing.text.trim() === ""}>
                        Save and ask again
                      </button>
                      <button type="button" className="secondary" onClick={() => setEditing(null)}>
                        Cancel
                      </button>
                    </div>
                  </div>
                ) : message.role === "user" ? (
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
                    This reply reached its length limit, so it is incomplete.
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
                  {message.role === "user" && !running && editing?.id !== message.id ? (
                    <button type="button" className="ghost small-button" onClick={() => setEditing({ id: message.id, text: message.content })}>
                      Edit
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
