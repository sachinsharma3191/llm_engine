import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Page from "@/app/page";
import { STORAGE_KEY } from "@/lib/threads";

const encoder = new TextEncoder();

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

function sseFrames(frames: string[]): Response {
  return new Response(
    new ReadableStream({
      start(controller) {
        for (const frame of frames) controller.enqueue(encoder.encode(frame));
        controller.close();
      },
    }),
    { status: 200, headers: { "content-type": "text/event-stream" } },
  );
}

const delta = (text: string, finish: string | null = null) =>
  `data: ${JSON.stringify({ choices: [{ delta: { content: text }, finish_reason: finish }] })}\n\n`;

interface ModelFixture {
  id: string;
  chat?: boolean;
  installed?: boolean;
  active?: boolean;
}

function catalogFrom(list: ModelFixture[]) {
  const active = list.find((m) => m.active !== false) ?? list[0];
  return {
    active: active?.id ?? null,
    loading: null,
    last_error: null,
    models: list.map((m) => ({
      id: m.id,
      architecture: "llama",
      params_billion: 0.5,
      chat: m.chat ?? true,
      gated: false,
      tested: true,
      note: "",
      installed: m.installed ?? true,
      active: m.id === active?.id,
      download: null,
    })),
  };
}

const CHAT_MODEL = { id: "chat/model", chat: true };

beforeEach(() => {
  window.localStorage.clear();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function mockApi(handlers: { models?: ModelFixture[]; chat?: (body: Record<string, unknown>, init: RequestInit) => Promise<Response> | Response }) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/catalog") return jsonResponse(catalogFrom(handlers.models ?? [CHAT_MODEL]));
    if (url === "/api/chat") return handlers.chat ? handlers.chat(JSON.parse(String(init?.body)), init ?? {}) : sseFrames(["data: [DONE]\n\n"]);
    if (url === "/api/chat/end") return jsonResponse({ chat_id: JSON.parse(String(init?.body)).chat_id, cancelled: 1 });
    throw new Error(`unexpected ${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

async function renderReady() {
  render(<Page />);
  await waitFor(() => expect(screen.getByRole("option", { name: /chat\/model/ })).toBeTruthy());
  await waitFor(() => expect((screen.getByLabelText("Message") as HTMLTextAreaElement).disabled).toBe(false));
}

function typeAndSend(text: string) {
  fireEvent.change(screen.getByLabelText("Message"), { target: { value: text } });
  fireEvent.click(screen.getByRole("button", { name: "Send" }));
}

describe("chat thread", () => {
  it("streams the reply into the conversation and sends the question as a message", async () => {
    const fetchMock = mockApi({ chat: () => sseFrames([delta("Hel"), delta("lo"), "data: [DONE]\n\n"]) });
    await renderReady();
    typeAndSend("say hello");
    await waitFor(() => expect(screen.getByText("Hello")).toBeTruthy());
    const body = JSON.parse(String(fetchMock.mock.calls.find((c) => String(c[0]) === "/api/chat")?.[1]?.body));
    expect(body.messages).toEqual([{ role: "user", content: "say hello" }]);
    expect(body.stream).toBe(true);
    expect(within(screen.getByLabelText("Conversation")).getByText("say hello")).toBeTruthy();
  });

  it("sends the whole conversation on the next question", async () => {
    const replies = ["first answer", "second answer"];
    const fetchMock = mockApi({
      chat: () => sseFrames([delta(replies.shift() ?? ""), "data: [DONE]\n\n"]),
    });
    await renderReady();
    typeAndSend("one");
    await waitFor(() => expect(screen.getByText("first answer")).toBeTruthy());
    typeAndSend("two");
    await waitFor(() => expect(screen.getByText("second answer")).toBeTruthy());
    const bodies = fetchMock.mock.calls
      .filter((c) => String(c[0]) === "/api/chat")
      .map((c) => JSON.parse(String(c[1]?.body)));
    expect(bodies[1].messages).toEqual([
      { role: "user", content: "one" },
      { role: "assistant", content: "first answer" },
      { role: "user", content: "two" },
    ]);
  });

  it("sends on Enter, and keeps Shift+Enter for a new line", async () => {
    const fetchMock = mockApi({ chat: () => sseFrames([delta("ok"), "data: [DONE]\n\n"]) });
    await renderReady();
    const box = screen.getByLabelText("Message");
    fireEvent.change(box, { target: { value: "line one" } });
    fireEvent.keyDown(box, { key: "Enter", shiftKey: true });
    expect(fetchMock.mock.calls.some((c) => String(c[0]) === "/api/chat")).toBe(false);
    fireEvent.keyDown(box, { key: "Enter" });
    await waitFor(() => expect(screen.getByText("ok")).toBeTruthy());
  });

  it("stops mid-reply with Escape and keeps the partial text", async () => {
    mockApi({
      chat: (_body, init) => {
        let controller!: ReadableStreamDefaultController<Uint8Array>;
        const body = new ReadableStream<Uint8Array>({
          start(c) {
            controller = c;
            c.enqueue(encoder.encode(delta("partial")));
          },
        });
        init.signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")));
        return new Response(body, { status: 200 });
      },
    });
    await renderReady();
    typeAndSend("go");
    await waitFor(() => expect(screen.getByText("partial")).toBeTruthy());
    await act(async () => {
      fireEvent.keyDown(window, { key: "Escape" });
    });
    await waitFor(() => expect(screen.getByText(/Stopped/)).toBeTruthy());
    expect(screen.getByText("partial")).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("shows the engine's error on the reply and keeps the conversation", async () => {
    mockApi({
      chat: () => sseFrames([delta("half"), 'event: error\ndata: {"type":"engine_error","message":"no room"}\n\n']),
    });
    await renderReady();
    typeAndSend("x");
    expect((await screen.findByRole("alert")).textContent).toContain("no room");
  });

  it("regenerates the last reply without repeating the question", async () => {
    let call = 0;
    const fetchMock = mockApi({
      chat: () => {
        call += 1;
        return sseFrames([delta(call === 1 ? "old reply" : "new reply"), "data: [DONE]\n\n"]);
      },
    });
    await renderReady();
    typeAndSend("question");
    await waitFor(() => expect(screen.getByText("old reply")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Regenerate" }));
    await waitFor(() => expect(screen.getByText("new reply")).toBeTruthy());
    expect(screen.queryByText("old reply")).toBeNull();
    const bodies = fetchMock.mock.calls.filter((c) => String(c[0]) === "/api/chat").map((c) => JSON.parse(String(c[1]?.body)));
    expect(bodies[1].messages).toEqual([{ role: "user", content: "question" }]);
  });

  it("regenerates into the same reply slot, keeping the thread and dropping later messages", async () => {
    let call = 0;
    mockApi({
      chat: () => {
        call += 1;
        return sseFrames([delta(call === 1 ? "old reply" : "new reply"), "data: [DONE]\n\n"]);
      },
    });
    await renderReady();
    typeAndSend("question");
    await waitFor(() => expect(screen.getByText("old reply")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Regenerate" }));
    await waitFor(() => expect(screen.getByText("new reply")).toBeTruthy());
    // Still one question and one answer, in the same thread.
    expect(document.querySelectorAll("article.msg-assistant")).toHaveLength(1);
    expect(document.querySelectorAll("article.msg-user")).toHaveLength(1);
  });

  it("edits a prompt and asks again from it, dropping the old answer", async () => {
    let call = 0;
    const fetchMock = mockApi({
      chat: () => {
        call += 1;
        return sseFrames([delta(call === 1 ? "answer to the first wording" : "answer to the new wording"), "data: [DONE]\n\n"]);
      },
    });
    await renderReady();
    typeAndSend("question");
    await waitFor(() => expect(screen.getByText("answer to the first wording")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    fireEvent.change(screen.getByLabelText("Edit prompt"), { target: { value: "a better question" } });
    fireEvent.click(screen.getByRole("button", { name: "Save and ask again" }));
    await waitFor(() => expect(screen.getByText("answer to the new wording")).toBeTruthy());
    expect(screen.queryByText("answer to the first wording")).toBeNull();
    expect(document.querySelectorAll("article.msg-user")).toHaveLength(1);
    expect(document.querySelectorAll("article.msg-assistant")).toHaveLength(1);
    const bodies = fetchMock.mock.calls.filter((c) => String(c[0]) === "/api/chat").map((c) => JSON.parse(String(c[1]?.body)));
    expect(bodies[1].messages).toEqual([{ role: "user", content: "a better question" }]);
    await waitFor(() => expect(window.localStorage.getItem(STORAGE_KEY)).toContain("a better question"), { timeout: 2000 });
  });

  it("saving an unchanged prompt just leaves edit mode and asks nothing again", async () => {
    const fetchMock = mockApi({ chat: () => sseFrames([delta("same answer"), "data: [DONE]\n\n"]) });
    await renderReady();
    typeAndSend("question");
    await waitFor(() => expect(screen.getByText("same answer")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    fireEvent.click(screen.getByRole("button", { name: "Save and ask again" }));
    expect(screen.queryByLabelText("Edit prompt")).toBeNull();
    expect(screen.getByText("same answer")).toBeTruthy();
    expect(fetchMock.mock.calls.filter((c) => String(c[0]) === "/api/chat")).toHaveLength(1);
  });

  it("cancels a prompt edit without changing the prompt or the answer", async () => {
    mockApi({ chat: () => sseFrames([delta("keep me"), "data: [DONE]\n\n"]) });
    await renderReady();
    typeAndSend("question");
    await waitFor(() => expect(screen.getByText("keep me")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    fireEvent.change(screen.getByLabelText("Edit prompt"), { target: { value: "discard" } });
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(document.querySelector("article.msg-user")?.textContent).toContain("question");
    expect(screen.getByText("keep me")).toBeTruthy();
    expect(screen.queryByText("discard")).toBeNull();
  });

  it("runs two chats at once: a new chat can send while another still answers, and stopping one leaves the other", async () => {
    const aborts: string[] = [];
    const fetchMock = mockApi({
      chat: (body, init) => {
        const text = String((body.messages as Array<{ content: string }>).at(-1)?.content);
        const stream = new ReadableStream<Uint8Array>({
          start(c) {
            c.enqueue(encoder.encode(delta(`reply to ${text}`)));
            init.signal?.addEventListener("abort", () => {
              aborts.push(text);
              c.error(new DOMException("aborted", "AbortError"));
            });
          },
        });
        return new Response(stream, { status: 200 });
      },
    });
    await renderReady();
    typeAndSend("alpha");
    await waitFor(() => expect(screen.getByText("reply to alpha")).toBeTruthy());

    // Another chat sends while alpha still answers.
    fireEvent.click(screen.getByRole("button", { name: /New chat/ }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeTruthy());
    typeAndSend("beta");
    await waitFor(() => expect(screen.getByText("reply to beta")).toBeTruthy());
    expect(fetchMock.mock.calls.filter((c) => String(c[0]) === "/api/chat")).toHaveLength(2);
    expect(aborts).toHaveLength(0);

    // Stop alpha from the banner: beta keeps streaming.
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(aborts).toEqual(["alpha"]));
    expect(screen.getByText("reply to beta")).toBeTruthy();
    expect(aborts).not.toContain("beta");
    await act(async () => {
      fireEvent.keyDown(window, { key: "Escape" });
    });
  });

  it("sends one chat id per chat, reused for every turn, and stops only the chat that is answering", async () => {
    let aborted = false;
    const fetchMock = mockApi({
      chat: (_body, init) => {
        const body = new ReadableStream<Uint8Array>({
          start(c) {
            c.enqueue(encoder.encode(delta("streaming")));
            init.signal?.addEventListener("abort", () => {
              aborted = true;
              c.error(new DOMException("aborted", "AbortError"));
            });
          },
        });
        return new Response(body, { status: 200 });
      },
    });
    await renderReady();
    typeAndSend("first");
    await waitFor(() => expect(screen.getByText("streaming")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Stop (Esc)" }));
    await waitFor(() => expect(aborted).toBe(true));
    const ended = fetchMock.mock.calls.filter((c) => String(c[0]) === "/api/chat/end");
    expect(ended).toHaveLength(1);
    const chatIdOfFirst = JSON.parse(String(ended[0][1]?.body)).chat_id;
    const sent = fetchMock.mock.calls.filter((c) => String(c[0]) === "/api/chat").map((c) => JSON.parse(String(c[1]?.body)));
    expect(sent[0].chat_id).toBe(chatIdOfFirst);

    // Same chat, next question: same chat id.
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeTruthy());
    typeAndSend("second");
    await waitFor(() => expect(fetchMock.mock.calls.filter((c) => String(c[0]) === "/api/chat").length).toBe(2));
    const again = fetchMock.mock.calls.filter((c) => String(c[0]) === "/api/chat").map((c) => JSON.parse(String(c[1]?.body)));
    expect(again[1].chat_id).toBe(chatIdOfFirst);
    await act(async () => {
      fireEvent.keyDown(window, { key: "Escape" });
    });
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeTruthy());

    // A new chat gets its own id.
    fireEvent.click(screen.getByRole("button", { name: /New chat/ }));
    await waitFor(() => expect(screen.getByLabelText("Message")).toBeTruthy());
    typeAndSend("third");
    await waitFor(() => expect(fetchMock.mock.calls.filter((c) => String(c[0]) === "/api/chat").length).toBe(3));
    const third = fetchMock.mock.calls.filter((c) => String(c[0]) === "/api/chat").map((c) => JSON.parse(String(c[1]?.body)))[2];
    expect(third.chat_id).not.toBe(chatIdOfFirst);
    await act(async () => {
      fireEvent.keyDown(window, { key: "Escape" });
    });
  });

  it("clears the chat only after confirming, and Cancel keeps the messages", async () => {
    mockApi({ chat: () => sseFrames([delta("keep this"), "data: [DONE]\n\n"]) });
    await renderReady();
    typeAndSend("question");
    await waitFor(() => expect(screen.getByText("keep this")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Clear history" }));
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.getByText("keep this")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Clear history" }));
    fireEvent.click(screen.getByRole("button", { name: "Clear" }));
    expect(screen.queryByText("keep this")).toBeNull();
    expect(document.querySelectorAll("article.msg")).toHaveLength(0);
  });

  it("clearing while a reply runs stops it, so nothing is added afterwards", async () => {
    let aborted = false;
    mockApi({
      chat: (_body, init) => {
        const body = new ReadableStream<Uint8Array>({
          start(c) {
            c.enqueue(encoder.encode(delta("partial")));
            init.signal?.addEventListener("abort", () => {
              aborted = true;
              c.error(new DOMException("aborted", "AbortError"));
            });
          },
        });
        return new Response(body, { status: 200 });
      },
    });
    await renderReady();
    typeAndSend("question");
    await waitFor(() => expect(screen.getByText("partial")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Clear history" }));
    fireEvent.click(screen.getByRole("button", { name: "Clear" }));
    await waitFor(() => expect(aborted).toBe(true));
    await waitFor(() => expect(screen.getByText("Ready")).toBeTruthy());
    expect(document.querySelectorAll("article.msg")).toHaveLength(0);
  });

  it("starts a new chat and lists both in the sidebar", async () => {
    mockApi({ chat: () => sseFrames([delta("hi"), "data: [DONE]\n\n"]) });
    await renderReady();
    typeAndSend("first topic");
    await waitFor(() => expect(screen.getByText("hi")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /New chat/ }));
    expect(document.querySelectorAll(".thread-open")).toHaveLength(2);
    expect(screen.queryByText("hi")).toBeNull();
  });

  it("saves threads and restores them on the next visit", async () => {
    mockApi({ chat: () => sseFrames([delta("remembered"), "data: [DONE]\n\n"]) });
    const first = render(<Page />);
    await waitFor(() => expect(screen.getByRole("option", { name: /chat\/model/ })).toBeTruthy());
    await waitFor(() => expect((screen.getByLabelText("Message") as HTMLTextAreaElement).disabled).toBe(false));
    typeAndSend("keep this");
    await waitFor(() => expect(screen.getByText("remembered")).toBeTruthy());
    await waitFor(() => expect(window.localStorage.getItem(STORAGE_KEY)).toContain("remembered"), { timeout: 2000 });
    first.unmount();
    render(<Page />);
    await waitFor(() => expect(within(screen.getByLabelText("Conversation")).getByText("keep this")).toBeTruthy());
    expect(screen.getByText("remembered")).toBeTruthy();
  });

  it("does not let a base model hold a chat; the composer says why", async () => {
    mockApi({ models: [{ id: "base/model", chat: false }, CHAT_MODEL, { id: "not/downloaded", installed: false }] });
    render(<Page />);
    await waitFor(() => expect(screen.getByRole("option", { name: /base\/model/ })).toBeTruthy());
    const base = screen.getByRole("option", { name: /base\/model/ }) as HTMLOptionElement;
    expect(base.disabled).toBe(true);
    expect((screen.getByRole("option", { name: /not\/downloaded/ }) as HTMLOptionElement).disabled).toBe(true);
    expect((screen.getByRole("button", { name: "Send" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("offers Load for a downloaded chat model that is not loaded", async () => {
    mockApi({ models: [CHAT_MODEL, { id: "other/chat", chat: true, installed: true, active: false }] });
    render(<Page />);
    await waitFor(() => expect(screen.getByRole("option", { name: /other\/chat/ })).toBeTruthy());
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "other/chat" } });
    expect(screen.getByRole("button", { name: "Load" })).toBeTruthy();
  });
  it("continues a reply that reaches its length automatically, into the same message", async () => {
    let call = 0;
    const fetchMock = mockApi({
      chat: () => {
        call += 1;
        if (call === 1) {
          return sseFrames([delta("const x = "), 'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n', "data: [DONE]\n\n"]);
        }
        return sseFrames([delta("42;"), "data: [DONE]\n\n"]);
      },
    });
    await renderReady();
    typeAndSend("show a constant");
    await waitFor(() => expect(screen.getByText("const x = 42;")).toBeTruthy());
    expect(screen.queryByText(/reached its length/)).toBeNull();
    const bodies = fetchMock.mock.calls.filter((c) => String(c[0]) === "/api/chat").map((c) => JSON.parse(String(c[1]?.body)));
    expect(bodies).toHaveLength(2);
    expect(bodies[1].continue_text).toBe("const x = ");
    expect(bodies[1].messages).toEqual([{ role: "user", content: "show a constant" }]);
  });

  it("shows a reply still incomplete after the automatic rounds, and Continue extends it", async () => {
    let call = 0;
    const fetchMock = mockApi({
      chat: () => {
        call += 1;
        const text = call <= 3 ? `part${call} ` : "end.";
        const finish = call <= 3 ? '"length"' : '"stop"';
        return sseFrames([delta(text), `data: {"choices":[{"delta":{},"finish_reason":${finish}}]}\n\n`, "data: [DONE]\n\n"]);
      },
    });
    await renderReady();
    typeAndSend("long answer");
    await waitFor(() => expect(screen.getByText(/reached its length/)).toBeTruthy());
    expect(call).toBe(3);
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    await waitFor(() => expect(screen.getByText(/part1 part2 part3 end\./)).toBeTruthy());
    const bodies = fetchMock.mock.calls.filter((c) => String(c[0]) === "/api/chat").map((c) => JSON.parse(String(c[1]?.body)));
    expect(bodies[3].messages).toEqual([{ role: "user", content: "long answer" }]);
    expect(bodies[3].continue_text).toBe("part1 part2 part3 ");
    // Continuing adds to the same reply: still one assistant message.
    expect(document.querySelectorAll("article.msg-assistant")).toHaveLength(1);
  });

  it("keeps the picker, settings and other chats usable while an answer streams", async () => {
    mockApi({
      chat: (_body, init) => {
        const body = new ReadableStream<Uint8Array>({
          start(c) {
            c.enqueue(encoder.encode(delta("still going")));
            init.signal?.addEventListener("abort", () => c.error(new DOMException("aborted", "AbortError")));
          },
        });
        return new Response(body, { status: 200 });
      },
    });
    await renderReady();
    typeAndSend("long question");
    await waitFor(() => expect(screen.getByText("still going")).toBeTruthy());
    expect((screen.getByLabelText("Model") as HTMLSelectElement).disabled).toBe(false);
    expect((screen.getByLabelText("Temperature") as HTMLInputElement).disabled).toBe(false);
    expect((screen.getByRole("button", { name: /Delete chat/ }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: /New chat/ }));
    await waitFor(() => expect(screen.getByText(/Answering in/)).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Open chat" }));
    await waitFor(() => expect(screen.getByText("still going")).toBeTruthy());
    await act(async () => {
      fireEvent.keyDown(window, { key: "Escape" });
    });
  });

  it("stops the running chat from the banner when another chat is open", async () => {
    let aborted = false;
    mockApi({
      chat: (_body, init) => {
        const body = new ReadableStream<Uint8Array>({
          start(c) {
            c.enqueue(encoder.encode(delta("still going")));
            init.signal?.addEventListener("abort", () => {
              aborted = true;
              c.error(new DOMException("aborted", "AbortError"));
            });
          },
        });
        return new Response(body, { status: 200 });
      },
    });
    await renderReady();
    typeAndSend("long question");
    await waitFor(() => expect(screen.getByText("still going")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /New chat/ }));
    await waitFor(() => expect(screen.getByText(/Answering in/)).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(aborted).toBe(true));
    await waitFor(() => expect(screen.queryByText(/Answering in/)).toBeNull());
  });

  it("does not pull the reader back to the bottom after scrolling up", async () => {
    const scrollIntoView = vi.fn();
    Element.prototype.scrollIntoView = scrollIntoView;
    let push!: (text: string) => void;
    mockApi({
      chat: (_body, init) => {
        const body = new ReadableStream<Uint8Array>({
          start(c) {
            push = (text) => c.enqueue(encoder.encode(delta(text)));
            push("one ");
            init.signal?.addEventListener("abort", () => c.error(new DOMException("aborted", "AbortError")));
          },
        });
        return new Response(body, { status: 200 });
      },
    });
    await renderReady();
    typeAndSend("scroll test");
    await waitFor(() => expect(screen.getByText("one")).toBeTruthy());
    const list = screen.getByLabelText("Conversation");
    Object.defineProperty(list, "scrollHeight", { configurable: true, value: 2000 });
    Object.defineProperty(list, "clientHeight", { configurable: true, value: 400 });
    list.scrollTop = 0;
    fireEvent.scroll(list);
    scrollIntoView.mockClear();
    await act(async () => {
      push("two ");
    });
    await waitFor(() => expect(screen.getByText(/one two/)).toBeTruthy());
    expect(scrollIntoView).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: /Latest/ })).toBeTruthy();
    await act(async () => {
      fireEvent.keyDown(window, { key: "Escape" });
    });
  });
});
