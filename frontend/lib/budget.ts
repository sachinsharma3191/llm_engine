/**
 * Picks a first-round token ceiling from the question. The ceiling is a safety
 * limit, not a target: a reply stops at end-of-sequence well before it. A reply
 * that does reach the ceiling is continued automatically, up to MAX_ROUNDS.
 */

export const MIN_BUDGET = 256;
export const MAX_BUDGET = 2048;
/** Each continuation round asks for this many more tokens. */
export const CONTINUE_CHUNK = 1024;
/** First round plus continuations: the most a single answer can grow to. */
export const MAX_ROUNDS = 3;

/** Words that usually mean a long, structured answer: code, lists, lessons, comparisons. */
const DEPTH_WORDS =
  /\b(code|examples?|implement|function|program|script|tutorial|teach|lesson|explain|step|steps|compare|comparison|list|detailed|in depth|guide|essay|article|write|build|walk me through|difference|differences|how to|why)\b/gi;

export function estimateBudget(prompt: string): number {
  const text = prompt.trim();
  if (text === "") return MIN_BUDGET;
  const words = text.split(/\s+/).length;
  const depthHits = Math.min(3, (text.match(DEPTH_WORDS) ?? []).length);
  // Short greetings and one-line facts stay small; long or structured asks get room.
  const length = Math.min(words, 400) * 3;
  const depth = depthHits * 320;
  const raw = MIN_BUDGET + length + depth;
  return Math.max(MIN_BUDGET, Math.min(MAX_BUDGET, Math.round(raw)));
}
