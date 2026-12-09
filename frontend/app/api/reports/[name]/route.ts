import { backendUrl, upstreamHeaders } from "@/lib/config";
import { REPORT_NAMES } from "@/lib/reports";

export const dynamic = "force-dynamic";

/** Same-origin proxy for one report. Only the names the engine serves are forwarded. */
export async function GET(_request: Request, context: { params: Promise<{ name: string }> }): Promise<Response> {
  const { name } = await context.params;
  if (!(REPORT_NAMES as readonly string[]).includes(name)) {
    return Response.json({ error: { type: "not_found", message: "unknown report" } }, { status: 404 });
  }
  try {
    const upstream = await fetch(`${backendUrl()}/v1/reports/${name}`, {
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
