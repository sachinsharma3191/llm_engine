/**
 * Server-only configuration. Read these in route handlers, never in client code.
 * ENGINE_API_KEY is a secret and must never reach the browser bundle.
 */

export function backendUrl(): string {
  const raw = process.env.ENGINE_API_URL ?? "http://127.0.0.1:8000";
  return raw.replace(/\/+$/, "");
}

export function upstreamHeaders(): Record<string, string> {
  const key = process.env.ENGINE_API_KEY;
  return key ? { authorization: `Bearer ${key}` } : {};
}

/** Largest request body the proxy will forward. Matches the engine's prompt limit. */
export const MAX_BODY_BYTES = 256 * 1024;
