import { adminToken, backendUrl, loadtestAllowed } from "@/lib/config";

export const dynamic = "force-dynamic";

const ID = /^lt-[0-9a-f]{16}$/;

export async function GET(_request: Request, context: { params: Promise<{ id: string }> }): Promise<Response> {
  if (!loadtestAllowed()) return new Response("load tests are disabled on this console", { status: 403 });
  const { id } = await context.params;
  if (!ID.test(id)) return new Response("unknown load test", { status: 404 });
  const token = adminToken();
  if (!token) return new Response("the engine has no admin token configured", { status: 403 });
  try {
    const upstream = await fetch(`${backendUrl()}/admin/loadtests/${id}/summary`, {
      headers: { "x-admin-token": token },
      cache: "no-store",
    });
    return new Response(upstream.body, {
      status: upstream.status,
      headers: { "content-type": "text/markdown; charset=utf-8" },
    });
  } catch {
    return new Response("the inference engine is unreachable", { status: 502 });
  }
}
