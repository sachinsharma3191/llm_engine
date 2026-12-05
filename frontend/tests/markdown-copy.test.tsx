import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Markdown } from "@/components/Markdown";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("code block copy", () => {
  it("copies just the code of each fenced block", async () => {
    const writeText = vi.fn(async () => undefined);
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    const source = "Intro\n\n```ts\nconst a = 1;\nconsole.log(a);\n```\n\nMiddle\n\n```\nplain\n```";
    render(<Markdown source={source} />);
    const buttons = screen.getAllByRole("button", { name: "Copy code" });
    expect(buttons).toHaveLength(2);
    fireEvent.click(buttons[0]);
    await waitFor(() => expect(writeText).toHaveBeenCalledWith("const a = 1;\nconsole.log(a);"));
    expect(await screen.findByText("Copied")).toBeTruthy();
    fireEvent.click(buttons[1]);
    await waitFor(() => expect(writeText).toHaveBeenLastCalledWith("plain"));
  });
});
