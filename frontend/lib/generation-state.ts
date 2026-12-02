/** Pure state for one generation. Rendering only reads from this; it never mutates it. */

export type Status = "idle" | "loading" | "streaming" | "done" | "error" | "cancelled";

export interface GenerationState {
  status: Status;
  text: string;
  finishReason: string | null;
  error: string | null;
}

export type Action =
  | { type: "start" }
  | { type: "token"; text: string }
  | { type: "finish"; reason: string }
  | { type: "error"; message: string }
  | { type: "done" }
  | { type: "cancel" }
  | { type: "reset" };

export const initialState: GenerationState = {
  status: "idle",
  text: "",
  finishReason: null,
  error: null,
};

export function generationReducer(state: GenerationState, action: Action): GenerationState {
  switch (action.type) {
    case "start":
      return { status: "loading", text: "", finishReason: null, error: null };
    case "token":
      return { ...state, status: "streaming", text: state.text + action.text };
    case "finish":
      return { ...state, finishReason: action.reason };
    case "done":
      // A stream that ends without a finish reason is still complete output.
      return { ...state, status: "done" };
    case "error":
      return { ...state, status: "error", error: action.message };
    case "cancel":
      // Keep whatever streamed before the cancel; the output is partial, not discarded.
      return state.status === "loading" || state.status === "streaming"
        ? { ...state, status: "cancelled" }
        : state;
    case "reset":
      return initialState;
  }
}

export function isBusy(status: Status): boolean {
  return status === "loading" || status === "streaming";
}
