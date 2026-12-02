import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Page from "@/app/page";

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

const chunk = (text: string, finish: string | null = null) =>
  `data: ${JSON.stringify({ choices: [{ text, finish_reason: finish }] })}\n\n`;

beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn());
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function mockFetch(handlers: { models?: unknown; completions: (init: RequestInit) => Promise<Response> | Response }) {
  vi.mocked(fetch).mockImplementation(async (input, init) => {
    const url = String(input);
    if (url.endsWith("/api/models")) return jsonResponse(handlers.models ?? { data: [{ id: "m1" }] });
    if (url.endsWith("/api/completions")) return handlers.completions(init ?? {});
    throw new Error(`unexpected ${url}`);
  });
}

async function renderPage() {
  render(<Page />);
  await waitFor(() => expect(screen.getByRole("option", { name: "m1" })).toBeTruthy());
}

describe("Page", () => {
  it("loads models into the selector", async () => {
    mockFetch({ completions: () => sseFrames([]) });
    await renderPage();
    expect((screen.getByLabelText("Model") as HTMLSelectElement).value).toBe("m1");
  });

  it("uses the chat endpoint for models that ship a chat template", async () => {
    vi.mocked(fetch).mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/models")) return jsonResponse({ data: [{ id: "chatty", chat_template: true }] });
      if (url.endsWith("/api/chat")) return sseFrames([chunk("ok", "stop"), "data: [DONE]\n\n"]);
      throw new Error(`unexpected ${url} ${String(init?.method)}`);
    });
    render(<Page />);
    await waitFor(() => expect(screen.getByRole("option", { name: /chatty/ })).toBeTruthy());
    fireEvent.change(screen.getByLabelText("Prompt"), { target: { value: "hello" } });
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(screen.getByLabelText("Output").textContent).toBe("ok"));
    const calls = vi.mocked(fetch).mock.calls.map((call) => String(call[0]));
    expect(calls).toContain("/api/chat");
    const body = JSON.parse(String(vi.mocked(fetch).mock.calls.find((c) => String(c[0]) === "/api/chat")?.[1]?.body));
    expect(body.messages).toEqual([{ role: "user", content: "hello" }]);
  });

  it("disables Generate for an empty prompt", async () => {
    mockFetch({ completions: () => sseFrames([]) });
    await renderPage();
    expect((screen.getByRole("button", { name: "Generate" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("streams tokens live and shows the finish reason, using Ctrl+Enter", async () => {
    mockFetch({
      completions: () => sseFrames([chunk("hel"), chunk("lo 🙂", "length"), "data: [DONE]\n\n"]),
    });
    await renderPage();
    const prompt = screen.getByLabelText("Prompt");
    fireEvent.change(prompt, { target: { value: "say hello" } });
    fireEvent.keyDown(prompt, { key: "Enter", ctrlKey: true });
    await waitFor(() => expect(screen.getByRole("status").textContent).toContain("Finished"));
    expect(screen.getByLabelText("Output").textContent).toBe("hello 🙂");
    expect(screen.getByRole("status").textContent).toContain("finish reason: length");
    const sent = JSON.parse(String(vi.mocked(fetch).mock.calls.at(-1)?.[1]?.body));
    expect(sent).toMatchObject({ prompt: "say hello", stream: true, model: "m1", max_tokens: 64 });
  });

  it("Escape cancels mid-stream and keeps the partial output", async () => {
    mockFetch({
      completions: (init) => {
        let controller!: ReadableStreamDefaultController<Uint8Array>;
        const body = new ReadableStream<Uint8Array>({
          start(c) {
            controller = c;
            c.enqueue(encoder.encode(chunk("partial")));
          },
        });
        init.signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")));
        return new Response(body, { status: 200 });
      },
    });
    await renderPage();
    fireEvent.change(screen.getByLabelText("Prompt"), { target: { value: "go" } });
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(screen.getByLabelText("Output").textContent).toBe("partial"));
    await act(async () => {
      fireEvent.keyDown(window, { key: "Escape" });
    });
    await waitFor(() => expect(screen.getByRole("status").textContent).toContain("Cancelled"));
    expect(screen.getByLabelText("Output").textContent).toBe("partial");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("shows the engine's error message when the request is refused", async () => {
    mockFetch({
      completions: () => jsonResponse({ error: { type: "overloaded", message: "too many concurrent requests" } }, 429),
    });
    await renderPage();
    fireEvent.change(screen.getByLabelText("Prompt"), { target: { value: "busy" } });
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    expect((await screen.findByRole("alert")).textContent).toContain("too many concurrent requests");
    expect(screen.getByRole("status").textContent).toContain("Failed");
  });

  it("renders a stream error event as an error, not as output", async () => {
    mockFetch({
      completions: () =>
        sseFrames([chunk("ok"), 'event: error\ndata: {"type":"engine_error","message":"no room"}\n\n']),
    });
    await renderPage();
    fireEvent.change(screen.getByLabelText("Prompt"), { target: { value: "x" } });
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    expect((await screen.findByRole("alert")).textContent).toContain("no room");
    expect(screen.getByLabelText("Output").textContent).toBe("ok");
  });

  it("says plainly when the model produced no text", async () => {
    mockFetch({ completions: () => sseFrames([chunk("", "stop"), "data: [DONE]\n\n"]) });
    await renderPage();
    fireEvent.change(screen.getByLabelText("Prompt"), { target: { value: "quiet" } });
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(screen.getByRole("status").textContent).toContain("no text"));
  });

  it("renders model output as text, never as markup", async () => {
    mockFetch({ completions: () => sseFrames([chunk("<img src=x onerror=alert(1)>"), "data: [DONE]\n\n"]) });
    await renderPage();
    fireEvent.change(screen.getByLabelText("Prompt"), { target: { value: "markup" } });
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(screen.getByLabelText("Output").textContent).toBe("<img src=x onerror=alert(1)>"));
    expect(screen.getByLabelText("Output").querySelector("img")).toBeNull();
  });
});
