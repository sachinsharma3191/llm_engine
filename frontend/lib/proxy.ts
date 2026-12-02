import { backendUrl, MAX_BODY_BYTES, upstreamHeaders } from "@/lib/config";

/** Same-origin proxy to one engine path. The body streams through and the browser's abort reaches the engine. */
export async function proxyPost(request: Request, path: string): Promise<Response> {
  const text = await request.text();
  if (new TextEncoder().encode(text).length > MAX_BODY_BYTES) {
    return Response.json(
      { error: { type: "invalid_request", message: "request body is too large" } },
      { status: 413 },
    );
  }
  let upstream: Response;
  try {
    upstream = await fetch(`${backendUrl()}${path}`, {
      method: "POST",
      headers: { "content-type": "application/json", ...upstreamHeaders() },
      body: text,
      signal: request.signal,
      cache: "no-store",
    });
  } catch {
    return Response.json(
      { error: { type: "unavailable", message: "the inference engine is unreachable" } },
      { status: 502 },
    );
  }
  return new Response(upstream.body, {
    status: upstream.status,
    headers: {
      "content-type": upstream.headers.get("content-type") ?? "application/json",
      "cache-control": "no-cache",
    },
  });
}
