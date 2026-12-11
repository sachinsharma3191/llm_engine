// Browser-side preferences that the chat and the admin area share. Stored in localStorage;
// anything unreadable or out of range falls back to the default.

export const TEMPERATURE_KEY = "engine.temperature";
export const DEFAULT_TEMPERATURE = 0.7;
export const TEMPERATURE_RANGE = { min: 0, max: 2 } as const;

export function isValidTemperature(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= TEMPERATURE_RANGE.min && value <= TEMPERATURE_RANGE.max;
}

export function readTemperature(storage: Pick<Storage, "getItem">): number {
  try {
    const raw = storage.getItem(TEMPERATURE_KEY);
    const value = raw === null ? NaN : Number(raw);
    return isValidTemperature(value) ? value : DEFAULT_TEMPERATURE;
  } catch {
    return DEFAULT_TEMPERATURE;
  }
}

/** Saves a temperature if it is in range. Returns false, and stores nothing, otherwise. */
export function saveTemperature(storage: Pick<Storage, "setItem">, value: number): boolean {
  if (!isValidTemperature(value)) return false;
  try {
    storage.setItem(TEMPERATURE_KEY, String(value));
    return true;
  } catch {
    return false;
  }
}
