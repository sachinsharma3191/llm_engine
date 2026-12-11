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

/** Server-only admin token for model downloads and switching. Never sent to the browser. */
export function adminToken(): string | undefined {
  return process.env.ENGINE_ADMIN_TOKEN || undefined;
}

/** Model control (download and switch) is off unless the operator turns it on. */
export function modelControlAllowed(): boolean {
  return process.env.ENGINE_ALLOW_MODEL_CONTROL === "1";
}

/** Load tests drive real traffic at the engine, so they are off unless the operator turns them on. */
export function loadtestAllowed(): boolean {
  return process.env.ENGINE_ALLOW_LOADTEST === "1";
}
