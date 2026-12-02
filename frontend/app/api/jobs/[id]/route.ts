import { backendUrl } from "@/lib/config";

export const dynamic = "force-dynamic";

export async function GET(_request: Request, context: { params: Promise<{ id: string }> }): Promise<Response> {
  const { id } = await context.params;
  if (!/^[a-f0-9]{32}$/.test(id)) {
    return Response.json({ error: { type: "not_found", message: "unknown job" } }, { status: 404 });
  }
  try {
    const upstream = await fetch(`${backendUrl()}/admin/models/jobs/${id}`, { cache: "no-store" });
    return new Response(upstream.body, {
      status: upstream.status,
      headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return Response.json({ error: { type: "unavailable", message: "the inference engine is unreachable" } }, { status: 502 });
  }
}
