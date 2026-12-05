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
    expect(screen.getByText("loaded")).toBeTruthy();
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

  it("keeps Load available for other downloaded models while a download runs", async () => {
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
    const loadButtons = within(screen.getByRole("table")).getAllByRole("button", { name: "Load" }) as HTMLButtonElement[];
    expect(loadButtons).toHaveLength(1);
    expect(loadButtons[0].disabled).toBe(false);
  });

  it("offers Load only for downloaded models that are not loaded, and Download only for missing ones", async () => {
    render(<ModelsPage />);
    await screen.findByText("Qwen/Qwen2.5-1.5B-Instruct");
    const table = within(screen.getByRole("table"));
    expect(table.queryAllByRole("button", { name: "Load" })).toHaveLength(0);
    expect(table.getAllByRole("button", { name: "Download" })).toHaveLength(1);
    expect(screen.getByText("not downloaded")).toBeTruthy();
  });
});

describe("Models page delete", () => {
  it("offers Delete only for installed, inactive models and removes after confirmation", async () => {
    const withInstalled = {
      ...catalog,
      models: [
        catalog.models[0],
        { ...catalog.models[1], installed: true, download: null },
      ],
    };
    const confirmSpy = vi.fn(() => true);
    vi.stubGlobal("confirm", confirmSpy);
    vi.mocked(fetch).mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/api/catalog") return json(withInstalled);
      if (url === "/api/admin/delete" && init?.method === "POST") return json({ model_id: "Qwen/Qwen2.5-1.5B-Instruct", freed_bytes: 3_221_225_472 });
      throw new Error(`unexpected ${url}`);
    });
    render(<ModelsPage />);
    await screen.findByText("Qwen/Qwen2.5-1.5B-Instruct");
    const table = screen.getByRole("table");
    const deletes = within(table).getAllByRole("button", { name: "Delete" });
    expect(deletes).toHaveLength(1);
    fireEvent.click(deletes[0]);
    await waitFor(() => expect(screen.getByRole("status").textContent).toContain("freed 3.0 GB"));
    expect(confirmSpy).toHaveBeenCalled();
  });

  it("does not delete when the operator cancels the confirmation", async () => {
    vi.stubGlobal("confirm", vi.fn(() => false));
    const withInstalled = { ...catalog, models: [{ ...catalog.models[1], installed: true, download: null }] };
    vi.mocked(fetch).mockImplementation(async (input) => {
      if (String(input) === "/api/catalog") return json(withInstalled);
      throw new Error("delete must not be called");
    });
    render(<ModelsPage />);
    await screen.findByText("Qwen/Qwen2.5-1.5B-Instruct");
    fireEvent.click(within(screen.getByRole("table")).getByRole("button", { name: "Delete" }));
    const calls = vi.mocked(fetch).mock.calls.map((c) => String(c[0]));
    expect(calls).not.toContain("/api/admin/delete");
  });
});

describe("Models page status panel", () => {
  it("shows service connections, free disk, phase timings and recent jobs", async () => {
    const status = {
      active: "Qwen/Qwen2.5-0.5B-Instruct",
      loading: null,
      last_error: null,
      state_db: { backend: "postgres", reachable: true },
      cache: { enabled: true, reachable: false },
      disk: { free_bytes: 5 * 1024 ** 3, total_bytes: 100 * 1024 ** 3 },
      last_switch: { model_id: "Qwen/Qwen2.5-0.5B-Instruct", finished: 1, release: 0.1, build: 1.4, install: 0.02 },
      recent_jobs: [
        { id: "a".repeat(32), kind: "download", model_id: "owner/m", status: "running", progress: 0.42, error: null, created: 1, finished: null },
      ],
    };
    vi.mocked(fetch).mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/catalog") return json(catalog);
      if (url === "/api/status") return json(status);
      throw new Error(`unexpected ${url}`);
    });
    render(<ModelsPage />);
    const panel = await screen.findByRole("region", { name: "Service status" });
    expect(within(panel).getByText("postgres")).toBeTruthy();
    expect(within(panel).getByText("unreachable")).toBeTruthy();
    expect(within(panel).getByText(/5\.0 GB/)).toBeTruthy();
    expect(within(panel).getByText(/build 1\.40 s/)).toBeTruthy();
    expect(within(panel).getByText("42%")).toBeTruthy();
  });
});
