// @vitest-environment node
import { describe, expect, it } from "vitest";
import { generationReducer, initialState, isBusy, type GenerationState } from "@/lib/generation-state";

function run(actions: Parameters<typeof generationReducer>[1][]): GenerationState {
  return actions.reduce(generationReducer, initialState);
}

describe("generationReducer", () => {
  it("moves through loading, streaming and done", () => {
    const state = run([
      { type: "start" },
      { type: "token", text: "a" },
      { type: "token", text: "b" },
      { type: "finish", reason: "length" },
      { type: "done" },
    ]);
    expect(state).toEqual({ status: "done", text: "ab", finishReason: "length", error: null });
  });

  it("a stream that ends without a finish reason is still done", () => {
    expect(run([{ type: "start" }, { type: "token", text: "x" }, { type: "done" }]).status).toBe("done");
  });

  it("cancel keeps partial output and marks it cancelled", () => {
    const state = run([{ type: "start" }, { type: "token", text: "part" }, { type: "cancel" }]);
    expect(state.status).toBe("cancelled");
    expect(state.text).toBe("part");
  });

  it("cancel does nothing once the generation has finished", () => {
    const finished = run([{ type: "start" }, { type: "done" }]);
    expect(generationReducer(finished, { type: "cancel" })).toBe(finished);
  });

  it("an error replaces the status and keeps the message", () => {
    const state = run([{ type: "start" }, { type: "error", message: "overloaded" }]);
    expect(state.status).toBe("error");
    expect(state.error).toBe("overloaded");
  });

  it("a new start clears the previous output", () => {
    const state = run([{ type: "start" }, { type: "token", text: "old" }, { type: "done" }, { type: "start" }]);
    expect(state.text).toBe("");
    expect(state.status).toBe("loading");
  });

  it("reports busy only while loading or streaming", () => {
    expect(isBusy("loading")).toBe(true);
    expect(isBusy("streaming")).toBe(true);
    expect(isBusy("done")).toBe(false);
    expect(isBusy("idle")).toBe(false);
  });
});
