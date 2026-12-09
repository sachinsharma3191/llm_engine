import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import ReportsPage from "@/app/reports/page";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("Reports page during an outage", () => {
  it("says the engine is unreachable when the gateway answers 502 for every report", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ error: { type: "unavailable", message: "the model service is unreachable" } }), {
          status: 502,
          headers: { "content-type": "application/json" },
        }),
      ),
    );
    render(<ReportsPage />);
    expect(await screen.findByText(/engine is unreachable/)).toBeTruthy();
    expect(screen.getAllByRole("alert")).toHaveLength(1);
  });

  it("names the first error when every report fails for a reason other than the engine being down", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ error: { type: "unauthorized", message: "missing or invalid admin token" } }), {
          status: 401,
          headers: { "content-type": "application/json" },
        }),
      ),
    );
    render(<ReportsPage />);
    expect(await screen.findByText(/No reports are available: missing or invalid admin token/)).toBeTruthy();
    expect(screen.queryByText(/engine is unreachable/)).toBeNull();
  });
});
