// @vitest-environment node
import { describe, expect, it } from "vitest";
import { MAX_BUDGET, MIN_BUDGET, estimateBudget } from "@/lib/budget";

describe("estimateBudget", () => {
  it("keeps short questions small", () => {
    expect(estimateBudget("hi")).toBeLessThan(400);
    expect(estimateBudget("what is 2 plus 2")).toBeLessThan(400);
  });

  it("gives structured asks room for code and lists", () => {
    const budget = estimateBudget("teach me typescript with code examples and explain each step");
    expect(budget).toBeGreaterThan(MIN_BUDGET + 800);
  });

  it("grows with a long prompt and never exceeds the maximum", () => {
    const long = Array.from({ length: 300 }, () => "explain").join(" ");
    expect(estimateBudget(long)).toBe(MAX_BUDGET);
  });

  it("is never below the minimum, even for an empty prompt", () => {
    expect(estimateBudget("   ")).toBe(MIN_BUDGET);
  });
});
