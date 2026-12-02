import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import ModelsPage from "@/app/models/page";

const catalog = {
  active: "Qwen/Qwen2.5-0.5B-Instruct",
  loading: null,
  last_error: null,
  models: [
    { id: "Qwen/Qwen2.5-0.5B-Instruct", architecture: "qwen2", params_billion: 0.5, chat: true, gated: false, tested: true, note: "", installed: true, active: true, download: null },
    { id: "Qwen/Qwen2.5-1.5B-Instruct", architecture: "qwen2", params_billion: 1.5, chat: true, gated: false, tested: false, note: "", installed: false, active: false, download: null },
  ],
};

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/catalog") return json(catalog);
    if (url === "/api/admin/download" && init?.method === "POST") return json({ job_id: "a".repeat(32), status: "running" }, 202);
    if (url.startsWith("/api/jobs/")) return json({ job_id: "a".repeat(32), kind: "download", model_id: "Qwen/Qwen2.5-1.5B-Instruct", status: "done", error: null });
    throw new Error(`unexpected ${url}`);
  }));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("Models page", () => {
  it("lists supported models with their status and the active one", async () => {
    render(<ModelsPage />);
    expect(await screen.findByText("Qwen/Qwen2.5-1.5B-Instruct")).toBeTruthy();
    expect(screen.getByText("active")).toBeTruthy();
    expect(screen.getByText("not downloaded")).toBeTruthy();
  });

  it("downloads a model not yet installed and reports the job", async () => {
    render(<ModelsPage />);
    await screen.findByText("Qwen/Qwen2.5-1.5B-Instruct");
    const table = screen.getByRole("table");
    fireEvent.click(within(table).getByRole("button", { name: "Download" }));
    await waitFor(() => expect(screen.getByRole("status").textContent).toContain("Download started: Qwen/Qwen2.5-1.5B-Instruct"));
    const posted = vi.mocked(fetch).mock.calls.find((c) => String(c[0]) === "/api/admin/download");
    expect(JSON.parse(String(posted?.[1]?.body))).toEqual({ model_id: "Qwen/Qwen2.5-1.5B-Instruct" });
  });

  it("shows a percentage and sizes for a running download", async () => {
    const downloading = {
      ...catalog,
      models: [
        catalog.models[0],
        { ...catalog.models[1], download: { downloaded_bytes: 7_000_000_000, total_bytes: 14_500_000_000, progress: 0.4827 } },
      ],
    };
    vi.mocked(fetch).mockImplementation(async (input) => {
      if (String(input) === "/api/catalog") return json(downloading);
      throw new Error("unexpected");
    });
    render(<ModelsPage />);
    expect(await screen.findByText("48%")).toBeTruthy();
    expect(screen.getByText(/6\.5 GB of 14/)).toBeTruthy();
    expect(screen.getByRole("progressbar", { name: /Download progress/ })).toBeTruthy();
  });

  it("keeps Use available for other models while a download runs", async () => {
    const downloading = {
      ...catalog,
      models: [
        { ...catalog.models[0], active: false },
        { ...catalog.models[1], download: { downloaded_bytes: 1, total_bytes: 10, progress: 0.1 } },
      ],
    };
    vi.mocked(fetch).mockImplementation(async (input) => {
      if (String(input) === "/api/catalog") return json(downloading);
      throw new Error("unexpected");
    });
    render(<ModelsPage />);
    await screen.findByText("10%");
    const useButtons = screen.getAllByRole("button", { name: "Use" }) as HTMLButtonElement[];
    expect(useButtons[0].disabled).toBe(false);
    expect(useButtons[1].disabled).toBe(true);
  });

  it("does not offer Use for the model already active", async () => {
    render(<ModelsPage />);
    await screen.findByText("Qwen/Qwen2.5-1.5B-Instruct");
    const useButtons = screen.getAllByRole("button", { name: "Use" }) as HTMLButtonElement[];
    expect(useButtons[0].disabled).toBe(true);
    expect(useButtons[1].disabled).toBe(false);
  });
});
