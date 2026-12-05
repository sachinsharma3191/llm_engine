import { proxyPost } from "@/lib/proxy";

export const dynamic = "force-dynamic";

/** Stops every request of one chat session. Other chats keep running. */
export async function POST(request: Request): Promise<Response> {
  return proxyPost(request, "/v1/chat/end");
}
