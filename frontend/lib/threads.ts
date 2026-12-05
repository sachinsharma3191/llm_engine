/**
 * Pure chat-thread state for the console. Every function returns a new object and
 * never mutates its input, so the page can keep the latest state in a ref.
 *
 * The engine keeps no conversation state. Each request sends the thread's history
 * again, trimmed to fit the engine's prompt limit.
 */

export type Role = "user" | "assistant";
/** "truncated": the engine stopped at the token limit, so the reply is incomplete. */
export type MessageStatus = "done" | "streaming" | "cancelled" | "error" | "truncated";

export interface Message {
  id: string;
  role: Role;
  content: string;
  status: MessageStatus;
  error: string | null;
}

export interface Thread {
  id: string;
  /** Created once with the chat and sent with every request in it, so the engine can stop this chat alone. */
  chatId: string;
  title: string;
  model: string;
  messages: Message[];
  updatedAt: number;
}

export interface ChatTurn {
  role: "system" | "user" | "assistant";
  content: string;
}

/** The engine rejects prompts over 32,768 characters after templating. Keep history well under that. */
export const HISTORY_CHAR_BUDGET = 20_000;
export const DEFAULT_TITLE = "New chat";
export const STORAGE_KEY = "engine-console-threads-v1";

let counter = 0;
export function newId(): string {
  counter += 1;
  return `${Date.now().toString(36)}-${counter.toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

export function createThread(model: string, now = Date.now()): Thread {
  return { id: newId(), chatId: newId(), title: DEFAULT_TITLE, model, messages: [], updatedAt: now };
}

export function titleFrom(text: string): string {
  const firstLine = text.trim().split("\n")[0] ?? "";
  if (firstLine === "") return DEFAULT_TITLE;
  return firstLine.length > 48 ? `${firstLine.slice(0, 47).trimEnd()}…` : firstLine;
}

function withThread(threads: Thread[], id: string, change: (thread: Thread) => Thread): Thread[] {
  return threads.map((thread) => (thread.id === id ? change(thread) : thread));
}

export function addMessage(threads: Thread[], threadId: string, role: Role, content: string, status: MessageStatus = "done"): { threads: Thread[]; messageId: string } {
  const message: Message = { id: newId(), role, content, status, error: null };
  const next = withThread(threads, threadId, (thread) => ({
    ...thread,
    title: thread.messages.length === 0 && role === "user" ? titleFrom(content) : thread.title,
    messages: [...thread.messages, message],
    updatedAt: Date.now(),
  }));
  return { threads: next, messageId: message.id };
}

export function appendText(threads: Thread[], threadId: string, messageId: string, text: string): Thread[] {
  return withThread(threads, threadId, (thread) => ({
    ...thread,
    messages: thread.messages.map((m) => (m.id === messageId ? { ...m, content: m.content + text } : m)),
  }));
}

export function setStatus(
  threads: Thread[],
  threadId: string,
  messageId: string,
  status: MessageStatus,
  error: string | null = null,
): Thread[] {
  return withThread(threads, threadId, (thread) => ({
    ...thread,
    messages: thread.messages.map((m) => (m.id === messageId ? { ...m, status, error } : m)),
  }));
}

/** Drop a message and everything after it, so the thread can answer again from there. */
export function truncateAt(threads: Thread[], threadId: string, messageId: string): Thread[] {
  return withThread(threads, threadId, (thread) => {
    const index = thread.messages.findIndex((m) => m.id === messageId);
    return index < 0 ? thread : { ...thread, messages: thread.messages.slice(0, index) };
  });
}

/** Drop every message after one, keeping that message itself. */
export function truncateAfter(threads: Thread[], threadId: string, messageId: string): Thread[] {
  return withThread(threads, threadId, (thread) => {
    const index = thread.messages.findIndex((m) => m.id === messageId);
    return index < 0 ? thread : { ...thread, messages: thread.messages.slice(0, index + 1) };
  });
}

/** Replace one message's text and status in place. The message keeps its place in the thread. */
export function setContent(threads: Thread[], threadId: string, messageId: string, content: string, status: MessageStatus): Thread[] {
  return withThread(threads, threadId, (thread) => ({
    ...thread,
    messages: thread.messages.map((m) => (m.id === messageId ? { ...m, content, status, error: null } : m)),
  }));
}

/** Empty one chat's history. The chat itself stays, with its title reset. */
export function clearMessages(threads: Thread[], threadId: string): Thread[] {
  return withThread(threads, threadId, (thread) => ({ ...thread, title: DEFAULT_TITLE, messages: [], updatedAt: Date.now() }));
}

export function setModel(threads: Thread[], threadId: string, model: string): Thread[] {
  return withThread(threads, threadId, (thread) => ({ ...thread, model }));
}

export function removeThread(threads: Thread[], threadId: string): Thread[] {
  return threads.filter((thread) => thread.id !== threadId);
}

/**
 * The messages to send for the next answer: every finished turn before the reply
 * being written, oldest first, trimmed from the front to fit the budget. The newest
 * user message is always kept, even if it alone is over budget.
 */
export function historyFor(thread: Thread, budget = HISTORY_CHAR_BUDGET): ChatTurn[] {
  const turns: ChatTurn[] = thread.messages
    .filter((m) => m.content.trim() !== "" && m.status !== "streaming" && m.status !== "error")
    .map((m) => ({ role: m.role, content: m.content }));
  let total = 0;
  const kept: ChatTurn[] = [];
  for (let i = turns.length - 1; i >= 0; i -= 1) {
    const size = turns[i].content.length;
    if (kept.length > 0 && total + size > budget) break;
    kept.unshift(turns[i]);
    total += size;
  }
  // The engine requires the last turn to be the user's question.
  while (kept.length > 0 && kept[kept.length - 1].role !== "user") kept.pop();
  return kept;
}

export function activeThread(threads: Thread[], id: string | null): Thread | null {
  return threads.find((thread) => thread.id === id) ?? null;
}

/** Newest first, the order the sidebar shows. */
export function sortThreads(threads: Thread[]): Thread[] {
  return [...threads].sort((a, b) => b.updatedAt - a.updatedAt);
}

interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

function isThread(value: unknown): value is Thread {
  if (typeof value !== "object" || value === null) return false;
  const t = value as Thread;
  return typeof t.id === "string" && typeof t.title === "string" && typeof t.model === "string" && Array.isArray(t.messages);
}

/** Reads saved threads. Anything unreadable is ignored, so a bad value never breaks the page. */
export function loadThreads(storage: StorageLike | null | undefined): Thread[] {
  if (!storage) return [];
  try {
    const raw = storage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(isThread).map((thread) => ({
      ...thread,
      // Chats saved before chat ids existed get one now, and keep it from then on.
      chatId: typeof thread.chatId === "string" && thread.chatId !== "" ? thread.chatId : newId(),
      // A reload cannot resume a stream: anything still marked streaming is finished as cancelled.
      messages: thread.messages.map((m) => (m.status === "streaming" ? { ...m, status: "cancelled" as const } : m)),
    }));
  } catch {
    return [];
  }
}

export function saveThreads(storage: StorageLike | null | undefined, threads: Thread[]): void {
  if (!storage) return;
  try {
    storage.setItem(STORAGE_KEY, JSON.stringify(threads));
  } catch {
    // Storage can be full or blocked; the conversation still works in memory.
  }
}
