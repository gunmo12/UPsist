import { handleRewritePost, InMemoryRateLimiter } from "../../../lib/rewrite-guard.ts";

export const runtime = "nodejs";

const rateLimiter = new InMemoryRateLimiter();

export async function POST(request: Request) {
  return handleRewritePost(request, { rateLimiter });
}
