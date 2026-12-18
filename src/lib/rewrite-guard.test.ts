import assert from "node:assert/strict";
import test from "node:test";

import { POST as rewriteRoutePost } from "../app/api/rewrite/route.ts";
import {
  handleRewritePost,
  InMemoryRateLimiter,
  MAX_BODY_BYTES,
  MAX_REQUESTS_PER_WINDOW,
  resolveRateLimitKey,
  UNVERIFIED_CLIENT_KEY,
} from "./rewrite-guard.ts";

function makeMockFetch(calls: number[]) {
  return (async () => {
    calls.push(1);
    return new Response(
      JSON.stringify({
        choices: [
          {
            message: {
              content: JSON.stringify({
                corrected_text: "교수님, 제출 기한을 하루만 연장해 주실 수 있을까요?",
                reasons: ["정중한 표현으로 다듬었습니다."],
                detected_tone: "다소 직접적",
                recommended_tone: "정중하고 간결함",
              }),
            },
          },
        ],
      }),
      { status: 200, headers: { "content-type": "application/json" } },
    );
  }) as typeof fetch;
}

function makeValidRequest(headers?: Record<string, string>) {
  return new Request("http://localhost:3000/api/rewrite", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      ...headers,
    },
    body: JSON.stringify({
      situation: "교수님께 과제 제출 기한 연장을 부탁하는 상황",
      message: "하루만 미뤄주시면 안 될까요?",
    }),
  });
}

test("임의 X-Forwarded-For 위조로 제한 버킷을 늘릴 수 없다 (기본 보수적 경계)", async () => {
  const rateLimiter = new InMemoryRateLimiter();
  const fetchCalls: number[] = [];
  const env = { DEEPSEEK_API_KEY: "dummy-test-key" };

  for (let i = 0; i < MAX_REQUESTS_PER_WINDOW; i += 1) {
    const req = makeValidRequest({ "x-forwarded-for": `198.51.100.${i + 1}` });
    assert.equal(resolveRateLimitKey(req, env), UNVERIFIED_CLIENT_KEY);
    const res = await handleRewritePost(req, {
      rateLimiter,
      env,
      fetchImpl: makeMockFetch(fetchCalls),
    });
    assert.equal(res.status, 200);
  }

  // 11th request with a brand-new forged XFF still hits the same conservative bucket -> 429
  const blockedRes = await handleRewritePost(
    makeValidRequest({ "x-forwarded-for": "203.0.113.250" }),
    {
      rateLimiter,
      env,
      fetchImpl: makeMockFetch(fetchCalls),
    },
  );
  assert.equal(blockedRes.status, 429);
  assert.equal(fetchCalls.length, MAX_REQUESTS_PER_WINDOW);
});

test("신뢰 프록시 홉 설정 시 좌측 위조 XFF를 무시하고 우측 신뢰 홉만 사용한다", async () => {
  const rateLimiter = new InMemoryRateLimiter({ maxRequests: 2 });
  const fetchCalls: number[] = [];
  const env = { DEEPSEEK_API_KEY: "dummy-test-key", TRUSTED_PROXY_HOPS: "1" };

  const req1 = makeValidRequest({ "x-forwarded-for": "1.1.1.1, 203.0.113.9" });
  const req2 = makeValidRequest({ "x-forwarded-for": "2.2.2.2, 3.3.3.3, 203.0.113.9" });
  const req3 = makeValidRequest({ "x-forwarded-for": "4.4.4.4, 203.0.113.9" });
  const otherPeer = makeValidRequest({ "x-forwarded-for": "5.5.5.5, 203.0.113.10" });

  assert.equal(resolveRateLimitKey(req1, env), "xff:203.0.113.9");
  assert.equal(resolveRateLimitKey(req2, env), "xff:203.0.113.9");
  assert.equal(resolveRateLimitKey(otherPeer, env), "xff:203.0.113.10");

  assert.equal((await handleRewritePost(req1, { rateLimiter, env, fetchImpl: makeMockFetch(fetchCalls) })).status, 200);
  assert.equal((await handleRewritePost(req2, { rateLimiter, env, fetchImpl: makeMockFetch(fetchCalls) })).status, 200);
  assert.equal((await handleRewritePost(req3, { rateLimiter, env, fetchImpl: makeMockFetch(fetchCalls) })).status, 429);
  assert.equal((await handleRewritePost(otherPeer, { rateLimiter, env, fetchImpl: makeMockFetch(fetchCalls) })).status, 200);
});

test("Content-Length가 없거나 허위 작은 값이어도 청크 스트림 초과 시 읽기를 즉시 중단하고 413을 반환한다", async () => {
  const env = { DEEPSEEK_API_KEY: "dummy-test-key" };
  const fetchCalls: number[] = [];

  for (const extraHeaders of [{}, { "content-length": "16" }] as Array<Record<string, string>>) {
    let pulledChunks = 0;
    let canceled = false;
    const chunk = new TextEncoder().encode("a".repeat(2_500));
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        pulledChunks += 1;
        if (pulledChunks <= 10) {
          controller.enqueue(chunk);
        } else {
          controller.close();
        }
      },
      cancel() {
        canceled = true;
      },
    });

    const request = new Request("http://localhost:3000/api/rewrite", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        ...extraHeaders,
      },
      body: stream,
      duplex: "half",
    } as RequestInit);

    const res = await handleRewritePost(request, {
      rateLimiter: new InMemoryRateLimiter(),
      env,
      fetchImpl: makeMockFetch(fetchCalls),
    });

    assert.equal(res.status, 413);
    assert.equal(canceled, true, "초과 시 스트림 읽기를 취소해야 한다");
    assert.ok(pulledChunks <= 4, `전체 스트림(10청크)을 끝까지 읽지 않아야 한다 (pulled=${pulledChunks})`);
    assert.equal(fetchCalls.length, 0);
  }
});

test("UTF-8 멀티바이트 본문이 바이트 상한을 초과하면 413을 반환한다", async () => {
  const env = { DEEPSEEK_API_KEY: "dummy-test-key" };
  const fetchCalls: number[] = [];
  // 2,100 Korean chars = 6,300 UTF-8 bytes (> MAX_BODY_BYTES 6,000) while UTF-16 length < 6,000
  const koreanPayload = JSON.stringify({
    situation: "테스트",
    message: "가".repeat(2_100),
  });
  assert.ok(koreanPayload.length < MAX_BODY_BYTES);
  assert.ok(new TextEncoder().encode(koreanPayload).byteLength > MAX_BODY_BYTES);

  const req = new Request("http://localhost:3000/api/rewrite", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: koreanPayload,
  });

  const res = await handleRewritePost(req, {
    rateLimiter: new InMemoryRateLimiter(),
    env,
    fetchImpl: makeMockFetch(fetchCalls),
  });
  assert.equal(res.status, 413);
  assert.equal(fetchCalls.length, 0);
});

test("정상 요청은 기존 응답 계약과 Cache-Control: no-store를 유지한다", async () => {
  const fetchCalls: number[] = [];
  const res = await handleRewritePost(makeValidRequest(), {
    rateLimiter: new InMemoryRateLimiter(),
    env: { DEEPSEEK_API_KEY: "dummy-test-key" },
    fetchImpl: makeMockFetch(fetchCalls),
  });

  assert.equal(res.status, 200);
  assert.equal(res.headers.get("cache-control"), "no-store");
  const json = (await res.json()) as {
    correctedText: string;
    reasons: string[];
    detectedTone: string;
    recommendedTone: string;
  };
  assert.match(json.correctedText, /교수님/);
  assert.equal(json.reasons.length, 1);
  assert.equal(fetchCalls.length, 1);
});

test("잘못된 TRUSTED_PROXY_HOPS 및 TRUSTED_CLIENT_IP_HEADER 설정은 예외 없이 보수적 기본 버킷으로 폴백한다", () => {
  const req = makeValidRequest({
    "x-forwarded-for": "1.1.1.1, 203.0.113.9",
    "cf-connecting-ip": "203.0.113.9",
  });

  for (const badHops of ["1oops", "1.5", "1e2", "+1", "-1", "0", "99999999999999999999999"]) {
    assert.equal(
      resolveRateLimitKey(req, { TRUSTED_PROXY_HOPS: badHops }),
      UNVERIFIED_CLIENT_KEY,
      `잘못된 TRUSTED_PROXY_HOPS(${badHops})는 보수적 버킷이어야 한다`,
    );
  }

  for (const badHeader of ["bad header\r\n", "x-bad:value", "x-forwarded-for", "123-invalid"]) {
    assert.equal(
      resolveRateLimitKey(req, { TRUSTED_CLIENT_IP_HEADER: badHeader }),
      UNVERIFIED_CLIENT_KEY,
      `잘못된 TRUSTED_CLIENT_IP_HEADER(${badHeader})는 TypeError 없이 보수적 버킷이어야 한다`,
    );
  }

  // Valid single-value trusted header still works when explicitly configured
  assert.equal(
    resolveRateLimitKey(req, { TRUSTED_CLIENT_IP_HEADER: "cf-connecting-ip" }),
    "hdr:203.0.113.9",
  );
});

test("실제 route.ts POST 진입점이 정상·초과·위조 XFF 요청 계약을 지킨다", async () => {
  const prevApiKey = process.env.DEEPSEEK_API_KEY;
  const prevHops = process.env.TRUSTED_PROXY_HOPS;
  const prevHeader = process.env.TRUSTED_CLIENT_IP_HEADER;
  const prevFetch = globalThis.fetch;
  const fetchCalls: number[] = [];

  process.env.DEEPSEEK_API_KEY = "dummy-route-key";
  delete process.env.TRUSTED_PROXY_HOPS;
  delete process.env.TRUSTED_CLIENT_IP_HEADER;
  globalThis.fetch = makeMockFetch(fetchCalls);

  try {
    // Oversized body with no Content-Length -> 413
    const oversizedStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode("x".repeat(MAX_BODY_BYTES + 100)));
        controller.close();
      },
    });
    const oversizedRes = await rewriteRoutePost(
      new Request("http://localhost:3000/api/rewrite", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: oversizedStream,
        duplex: "half",
      } as RequestInit),
    );
    assert.equal(oversizedRes.status, 413);

    // Normal requests with rotating forged XFF share conservative bucket and hit 429 on limit
    let okCount = 0;
    let limited = false;
    for (let i = 0; i < MAX_REQUESTS_PER_WINDOW + 1; i += 1) {
      const res = await rewriteRoutePost(
        makeValidRequest({ "x-forwarded-for": `198.51.100.${i + 10}` }),
      );
      if (res.status === 200) {
        okCount += 1;
      } else if (res.status === 429) {
        limited = true;
      }
    }
    assert.ok(okCount >= 1, "정상 요청이 200 응답을 반환해야 한다");
    assert.equal(limited, true, "위조 XFF로 제한을 우회할 수 없어야 한다");
  } finally {
    globalThis.fetch = prevFetch;
    if (prevApiKey === undefined) delete process.env.DEEPSEEK_API_KEY;
    else process.env.DEEPSEEK_API_KEY = prevApiKey;
    if (prevHops === undefined) delete process.env.TRUSTED_PROXY_HOPS;
    else process.env.TRUSTED_PROXY_HOPS = prevHops;
    if (prevHeader === undefined) delete process.env.TRUSTED_CLIENT_IP_HEADER;
    else process.env.TRUSTED_CLIENT_IP_HEADER = prevHeader;
  }
});
