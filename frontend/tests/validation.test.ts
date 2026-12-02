// @vitest-environment node
import { describe, expect, it } from "vitest";
import { validateInputs, type GenerationInputs } from "@/lib/validation";

const valid: GenerationInputs = { prompt: "hi", maxTokens: 64, temperature: 0, topP: 1, topK: 0, seed: "" };

describe("validateInputs", () => {
  it("accepts the defaults", () => {
    expect(validateInputs(valid)).toBeNull();
  });

  it("rejects an empty prompt", () => {
    expect(validateInputs({ ...valid, prompt: "   " })).toMatch(/prompt/i);
  });

  it("rejects a cleared max-tokens field (0) before it reaches the engine", () => {
    expect(validateInputs({ ...valid, maxTokens: 0 })).toMatch(/Max tokens/);
  });

  it("rejects top-p of 0, which the engine refuses", () => {
    expect(validateInputs({ ...valid, topP: 0 })).toMatch(/Top-p/);
  });

  it("rejects out-of-range temperature and top-k", () => {
    expect(validateInputs({ ...valid, temperature: 3 })).toMatch(/Temperature/);
    expect(validateInputs({ ...valid, topK: 1.5 })).toMatch(/Top-k/);
  });

  it("allows an empty seed but rejects a negative one", () => {
    expect(validateInputs({ ...valid, seed: "" })).toBeNull();
    expect(validateInputs({ ...valid, seed: "-1" })).toMatch(/Seed/);
  });
});
