import { describe, expect, it } from "vitest";
import { DEFAULT_TEMPERATURE, TEMPERATURE_KEY, readTemperature, saveTemperature } from "@/lib/preferences";

function memory(initial: Record<string, string> = {}) {
  const store = new Map(Object.entries(initial));
  return {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => void store.set(key, value),
    raw: store,
  };
}

describe("temperature preference", () => {
  it("falls back to the default when nothing is stored", () => {
    expect(readTemperature(memory())).toBe(DEFAULT_TEMPERATURE);
  });

  it("reads a stored value in range", () => {
    expect(readTemperature(memory({ [TEMPERATURE_KEY]: "1.2" }))).toBe(1.2);
  });

  it("ignores stored values that are out of range or not numbers", () => {
    expect(readTemperature(memory({ [TEMPERATURE_KEY]: "9" }))).toBe(DEFAULT_TEMPERATURE);
    expect(readTemperature(memory({ [TEMPERATURE_KEY]: "warm" }))).toBe(DEFAULT_TEMPERATURE);
  });

  it("saves only values in range", () => {
    const store = memory();
    expect(saveTemperature(store, 0.4)).toBe(true);
    expect(store.raw.get(TEMPERATURE_KEY)).toBe("0.4");
    expect(saveTemperature(store, 3)).toBe(false);
    expect(saveTemperature(store, Number.NaN)).toBe(false);
    expect(store.raw.get(TEMPERATURE_KEY)).toBe("0.4");
  });
});
