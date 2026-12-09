import { backendUrl, upstreamHeaders } from "@/lib/config";

export const dynamic = "force-dynamic";

const LAYERS = ["backend", "gateway"] as const;
const MAX_LIMIT = 5000;

/** Same-origin proxy to one layer's history file. The layer and the limit are checked before forwarding. */
export async function GET(request: Request, context: { params: Promise<{ layer: string }> }): Promise<Response> {
  const { layer } = await context.params;
  if (!(LAYERS as readonly string[]).includes(layer)) {
    return Response.json({ error: { type: "not_found", message: "unknown history layer" } }, { status: 404 });
  }
  const raw = new URL(request.url).searchParams.get("limit") ?? "720";
  const limit = /^\d+$/.test(raw) ? Math.min(Math.max(Number(raw), 1), MAX_LIMIT) : 720;
  try {
    const upstream = await fetch(`${backendUrl()}/v1/history/${layer}?limit=${limit}`, {
      headers: upstreamHeaders(),
      cache: "no-store",
    });
    return new Response(upstream.body, {
      status: upstream.status,
      headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return Response.json({ error: { type: "unavailable", message: "the inference engine is unreachable" } }, { status: 502 });
  }
}
