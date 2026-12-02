import { backendUrl, upstreamHeaders } from "@/lib/config";

export const dynamic = "force-dynamic";

export async function GET(): Promise<Response> {
  try {
    const upstream = await fetch(`${backendUrl()}/v1/models`, {
      headers: upstreamHeaders(),
      cache: "no-store",
    });
    return new Response(upstream.body, {
      status: upstream.status,
      headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return Response.json(
      { error: { type: "unavailable", message: "the inference engine is unreachable" } },
      { status: 502 },
    );
  }
}
