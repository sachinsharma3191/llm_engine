import { MAX_BODY_BYTES, adminToken, backendUrl, loadtestAllowed } from "@/lib/config";

export const dynamic = "force-dynamic";

function refused(status: number, type: string, message: string): Response {
  return Response.json({ error: { type, message } }, { status });
}

/** Same-origin proxy for the load-test console. The admin token is attached on the server only. */
async function forward(path: string, init: RequestInit): Promise<Response> {
  const token = adminToken();
  if (!token) return refused(403, "forbidden", "the engine has no admin token configured");
  try {
    const upstream = await fetch(`${backendUrl()}${path}`, {
      ...init,
      headers: { ...(init.headers as Record<string, string> | undefined), "x-admin-token": token },
      cache: "no-store",
    });
    return new Response(upstream.body, {
      status: upstream.status,
      headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return refused(502, "unavailable", "the inference engine is unreachable");
  }
}

export async function GET(): Promise<Response> {
  if (!loadtestAllowed()) return refused(403, "forbidden", "load tests are disabled on this console");
  return forward("/admin/loadtests", { method: "GET" });
}

export async function POST(request: Request): Promise<Response> {
  if (!loadtestAllowed()) return refused(403, "forbidden", "load tests are disabled on this console");
  const body = await request.text();
  if (body.length > MAX_BODY_BYTES) return refused(413, "too_large", "the request is too large");
  return forward("/admin/loadtests", { method: "POST", headers: { "content-type": "application/json" }, body });
}
