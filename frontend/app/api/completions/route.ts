import { proxyPost } from "@/lib/proxy";

export const dynamic = "force-dynamic";

/** Raw-prompt completions, for base (non-chat) models. */
export async function POST(request: Request): Promise<Response> {
  return proxyPost(request, "/v1/completions");
}
