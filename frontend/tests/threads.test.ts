// @vitest-environment node
import { describe, expect, it } from "vitest";
import {
  STORAGE_KEY,
  addMessage,
  appendText,
  createThread,
  historyFor,
  loadThreads,
  saveThreads,
  setStatus,
  titleFrom,
  truncateAt,
  type Thread,
} from "@/lib/threads";

function memoryStorage(initial: Record<string, string> = {}) {
  const data = new Map(Object.entries(initial));
  return {
    getItem: (key: string) => data.get(key) ?? null,
    setItem: (key: string, value: string) => void data.set(key, value),
    raw: data,
  };
}

describe("threads", () => {
  it("names a thread after its first question and keeps later titles", () => {
    const thread = createThread("m");
    const first = addMessage([thread], thread.id, "user", "How does comptime work in Zig?");
    expect(first.threads[0].title).toBe("How does comptime work in Zig?");
    const second = addMessage(first.threads, thread.id, "user", "A different question");
    expect(second.threads[0].title).toBe("How does comptime work in Zig?");
  });

  it("shortens long titles and falls back for blank ones", () => {
    expect(titleFrom("   ")).toBe("New chat");
    expect(titleFrom("x".repeat(80))).toHaveLength(48);
    expect(titleFrom("first line\nsecond line")).toBe("first line");
  });

  it("streams text into one message and marks it done", () => {
    const thread = createThread("m");
    const user = addMessage([thread], thread.id, "user", "hi");
    const reply = addMessage(user.threads, thread.id, "assistant", "", "streaming");
    let threads = appendText(reply.threads, thread.id, reply.messageId, "Hel");
    threads = appendText(threads, thread.id, reply.messageId, "lo");
    threads = setStatus(threads, thread.id, reply.messageId, "done");
    const message = threads[0].messages[1];
    expect(message).toMatchObject({ content: "Hello", status: "done" });
  });

  it("sends the whole finished history, oldest first, ending with the user's question", () => {
    let thread: Thread = createThread("m");
    let threads = addMessage([thread], thread.id, "user", "one").threads;
    threads = addMessage(threads, thread.id, "assistant", "uno").threads;
    threads = addMessage(threads, thread.id, "user", "two").threads;
    thread = threads[0];
    expect(historyFor(thread)).toEqual([
      { role: "user", content: "one" },
      { role: "assistant", content: "uno" },
      { role: "user", content: "two" },
    ]);
  });

  it("leaves out streaming and failed replies from the history", () => {
    const thread = createThread("m");
    let threads = addMessage([thread], thread.id, "user", "q").threads;
    const failed = addMessage(threads, thread.id, "assistant", "", "error");
    threads = setStatus(failed.threads, thread.id, failed.messageId, "error", "boom");
    threads = addMessage(threads, thread.id, "assistant", "partial", "streaming").threads;
    threads = addMessage(threads, thread.id, "user", "again").threads;
    expect(historyFor(threads[0]).map((t) => t.content)).toEqual(["q", "again"]);
  });

  it("trims the oldest turns to fit the budget and keeps the newest question", () => {
    const thread = createThread("m");
    let threads = addMessage([thread], thread.id, "user", "a".repeat(40)).threads;
    threads = addMessage(threads, thread.id, "assistant", "b".repeat(40)).threads;
    threads = addMessage(threads, thread.id, "user", "c".repeat(40)).threads;
    const trimmed = historyFor(threads[0], 90);
    expect(trimmed.map((t) => t.content[0])).toEqual(["b", "c"]);
    // One question over budget is still sent, rather than sending nothing.
    expect(historyFor(threads[0], 10).map((t) => t.content[0])).toEqual(["c"]);
  });

  it("truncates from a message so a reply can be regenerated", () => {
    const thread = createThread("m");
    let threads = addMessage([thread], thread.id, "user", "q").threads;
    const reply = addMessage(threads, thread.id, "assistant", "old answer");
    threads = addMessage(reply.threads, thread.id, "user", "follow-up").threads;
    const cut = truncateAt(threads, thread.id, reply.messageId);
    expect(cut[0].messages.map((m) => m.content)).toEqual(["q"]);
  });

  it("saves and restores threads, finishing any stream that was cut off", () => {
    const thread = createThread("m");
    const reply = addMessage([thread], thread.id, "assistant", "half", "streaming");
    const storage = memoryStorage();
    saveThreads(storage, reply.threads);
    const restored = loadThreads(storage);
    expect(restored[0].messages[0]).toMatchObject({ content: "half", status: "cancelled" });
  });

  it("ignores unreadable or malformed storage", () => {
    expect(loadThreads(null)).toEqual([]);
    expect(loadThreads(memoryStorage({ [STORAGE_KEY]: "{not json" }))).toEqual([]);
    expect(loadThreads(memoryStorage({ [STORAGE_KEY]: JSON.stringify([{ nope: true }]) }))).toEqual([]);
  });

  it("does not throw when storage refuses writes", () => {
    const storage = {
      getItem: () => null,
      setItem: () => {
        throw new Error("quota exceeded");
      },
    };
    expect(() => saveThreads(storage, [createThread("m")])).not.toThrow();
  });
});

describe("in-place replies", () => {
  it("truncateAfter keeps the message and drops what follows", async () => {
    const { truncateAfter, addMessage, createThread } = await import("@/lib/threads");
    let threads = [createThread("m")];
    const id = threads[0].id;
    const q = addMessage(threads, id, "user", "q");
    const a = addMessage(q.threads, id, "assistant", "a", "done");
    const later = addMessage(a.threads, id, "user", "later");
    const cut = truncateAfter(later.threads, id, a.messageId);
    expect(cut[0].messages.map((m) => m.content)).toEqual(["q", "a"]);
  });

  it("setContent replaces text and status without moving the message", async () => {
    const { setContent, addMessage, createThread } = await import("@/lib/threads");
    const threads = [createThread("m")];
    const id = threads[0].id;
    const a = addMessage(threads, id, "assistant", "old", "done");
    const next = setContent(a.threads, id, a.messageId, "new", "done");
    expect(next[0].messages).toHaveLength(1);
    expect(next[0].messages[0]).toMatchObject({ id: a.messageId, content: "new", status: "done" });
  });
});

describe("chat ids", () => {
  it("a new chat gets a chat id that later messages keep", async () => {
    const { createThread, addMessage } = await import("@/lib/threads");
    const first = createThread("m");
    const second = createThread("m");
    expect(first.chatId).not.toBe(second.chatId);
    const added = addMessage([first], first.id, "user", "hello");
    expect(added.threads[0].chatId).toBe(first.chatId);
  });

  it("chats saved before chat ids existed get one when loaded, and keep it", async () => {
    const { loadThreads, STORAGE_KEY } = await import("@/lib/threads");
    const saved = [{ id: "t1", title: "old", model: "m", messages: [], updatedAt: 1 }];
    const storage = { getItem: () => JSON.stringify(saved), setItem: () => undefined };
    const [loaded] = loadThreads(storage);
    expect(typeof loaded.chatId).toBe("string");
    expect(loaded.chatId.length).toBeGreaterThan(0);
    expect(STORAGE_KEY).toBeTruthy();
  });
});
