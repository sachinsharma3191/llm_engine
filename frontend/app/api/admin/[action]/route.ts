import { adminToken, backendUrl, modelControlAllowed } from "@/lib/config";

export const dynamic = "force-dynamic";

const ACTIONS = new Set(["download", "load", "delete"]);

/**
 * Model control proxy. The admin token is attached here, on the server, so the
 * browser never holds it. Refused unless ENGINE_ALLOW_MODEL_CONTROL=1.
 */
export async function POST(request: Request, context: { params: Promise<{ action: string }> }): Promise<Response> {
  if (!modelControlAllowed()) {
    return Response.json({ error: { type: "forbidden", message: "model control is disabled on this console" } }, { status: 403 });
  }
  const { action } = await context.params;
  if (!ACTIONS.has(action)) {
    return Response.json({ error: { type: "not_found", message: "unknown model action" } }, { status: 404 });
  }
  const token = adminToken();
  if (!token) {
    return Response.json({ error: { type: "forbidden", message: "the engine has no admin token configured" } }, { status: 403 });
  }
  const body = await request.text();
  try {
    const upstream = await fetch(`${backendUrl()}/admin/models/${action}`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-admin-token": token },
      body,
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
