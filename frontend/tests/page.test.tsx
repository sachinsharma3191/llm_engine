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

interface ModelFixture {
  id: string;
  chat?: boolean;
  chat_template?: boolean;
  installed?: boolean;
}

/** The catalog the console reads: the first model is the loaded one. */
function catalogFrom(list: ModelFixture[]) {
  return {
    active: list[0]?.id ?? null,
    loading: null,
    last_error: null,
    models: list.map((m, index) => ({
      id: m.id,
      architecture: "llama",
      params_billion: 0.5,
      chat: m.chat ?? m.chat_template === true,
      gated: false,
      tested: true,
      note: "",
      installed: m.installed ?? true,
      active: index === 0,
      download: null,
    })),
  };
}

function mockFetch(handlers: { models?: ModelFixture[]; completions: (init: RequestInit) => Promise<Response> | Response }) {
  vi.mocked(fetch).mockImplementation(async (input, init) => {
    const url = String(input);
    if (url.endsWith("/api/catalog")) return jsonResponse(catalogFrom(handlers.models ?? [{ id: "m1" }]));
    if (url.endsWith("/api/completions")) return handlers.completions(init ?? {});
    throw new Error(`unexpected ${url}`);
  });
}

async function renderPage() {
  render(<Page />);
  await waitFor(() => expect(screen.getByRole("option", { name: /^m1/ })).toBeTruthy());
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
      if (url.endsWith("/api/catalog")) return jsonResponse(catalogFrom([{ id: "chatty", chat_template: true }]));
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

describe("Model dropdown", () => {
  it("lists every catalog model, marking downloads and disabling the ones not downloaded", async () => {
    mockFetch({
      models: [
        { id: "loaded/model" },
        { id: "ready/model", installed: true },
        { id: "missing/model", installed: false },
      ],
      completions: () => sseFrames([]),
    });
    render(<Page />);
    await waitFor(() => expect(screen.getByRole("option", { name: /missing\/model/ })).toBeTruthy());
    const missing = screen.getByRole("option", { name: /missing\/model/ }) as HTMLOptionElement;
    expect(missing.disabled).toBe(true);
    expect(missing.textContent).toContain("not downloaded");
    expect((screen.getByRole("option", { name: /ready\/model/ }) as HTMLOptionElement).disabled).toBe(false);
    expect((screen.getByRole("option", { name: /loaded\/model/ }) as HTMLOptionElement).textContent).toContain("loaded");
  });

  it("explains a model that is not downloaded and keeps Generate off", async () => {
    mockFetch({ models: [{ id: "loaded/model" }, { id: "missing/model", installed: false }], completions: () => sseFrames([]) });
    render(<Page />);
    await waitFor(() => expect(screen.getByRole("option", { name: /^loaded\/model/ })).toBeTruthy());
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "missing/model" } });
    expect(screen.getByText(/Not downloaded/)).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Prompt"), { target: { value: "hi" } });
    expect((screen.getByRole("button", { name: "Generate" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("loads a downloaded model that is not active before generating", async () => {
    let jobPolls = 0;
    vi.mocked(fetch).mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/catalog")) {
        return jsonResponse(catalogFrom([{ id: "loaded/model" }, { id: "other/model", installed: true }]));
      }
      if (url === "/api/admin/load" && init?.method === "POST") return jsonResponse({ job_id: "a".repeat(32) }, 202);
      if (url.startsWith("/api/jobs/")) {
        jobPolls += 1;
        return jsonResponse({ job_id: "a".repeat(32), kind: "load", model_id: "other/model", status: "done", error: null });
      }
      throw new Error(`unexpected ${url}`);
    });
    render(<Page />);
    await waitFor(() => expect(screen.getByRole("option", { name: /^loaded\/model/ })).toBeTruthy());
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "other/model" } });
    expect((screen.getByRole("button", { name: "Generate" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Load this model" }));
    await waitFor(() => expect(jobPolls).toBeGreaterThan(0), { timeout: 4000 });
  });
});

describe("Model follows the engine", () => {
  it("switches the dropdown when the loaded model changes, keeping the user's pick otherwise", async () => {
    let active = "first/model";
    vi.mocked(fetch).mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/catalog")) {
        const list = active === "first/model"
          ? [{ id: "first/model" }, { id: "second/model" }]
          : [{ id: "second/model" }, { id: "first/model" }];
        return jsonResponse(catalogFrom(list));
      }
      throw new Error(`unexpected ${url}`);
    });
    render(<Page />);
    await waitFor(() => expect(screen.getByRole("option", { name: /first\/model/ })).toBeTruthy());
    expect((screen.getByLabelText("Model") as HTMLSelectElement).value).toBe("first/model");

    // The engine loads another model: the console follows on the next refresh.
    active = "second/model";
    await act(async () => {
      window.dispatchEvent(new Event("focus"));
    });
    await waitFor(() => expect((screen.getByLabelText("Model") as HTMLSelectElement).value).toBe("second/model"));
  });
});

