import { proxyPost } from "@/lib/proxy";

export const dynamic = "force-dynamic";

/** Chat completions, for instruction-tuned models. The engine applies the model's chat template. */
export async function POST(request: Request): Promise<Response> {
  return proxyPost(request, "/v1/chat/completions");
}
