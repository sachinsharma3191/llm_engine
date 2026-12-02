/**
 * Client-side checks that mirror the engine's request schema, so the console can
 * explain a bad value before sending it. The engine stays the authority.
 */

export interface GenerationInputs {
  prompt: string;
  maxTokens: number;
  temperature: number;
  topP: number;
  topK: number;
  seed: string;
}

export function validateInputs(inputs: GenerationInputs): string | null {
  if (inputs.prompt.trim() === "") return "Enter a prompt.";
  if (!Number.isInteger(inputs.maxTokens) || inputs.maxTokens < 1 || inputs.maxTokens > 4096)
    return "Max tokens must be a whole number from 1 to 4096.";
  if (!Number.isFinite(inputs.temperature) || inputs.temperature < 0 || inputs.temperature > 2)
    return "Temperature must be between 0 and 2.";
  if (!Number.isFinite(inputs.topP) || inputs.topP <= 0 || inputs.topP > 1)
    return "Top-p must be above 0 and at most 1.";
  if (!Number.isInteger(inputs.topK) || inputs.topK < 0 || inputs.topK > 1000)
    return "Top-k must be a whole number from 0 to 1000.";
  if (inputs.seed.trim() !== "") {
    const seed = Number(inputs.seed);
    if (!Number.isInteger(seed) || seed < 0) return "Seed must be a whole number of 0 or more, or empty.";
  }
  return null;
}
