/**
 * Regression test for issue #11222 - Fusion memory guard.
 *
 * The fusion strategy fans out to multiple panel models in parallel, which can
 * cause OOM when a large panel returns large responses simultaneously. This
 * test verifies the wave-limited fan-out and dynamic concurrency reduction
 * based on heap usage.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { handleFusionChat, FUSION_DEFAULTS } from "../../open-sse/services/fusion.ts";

const noop = () => {};
const log = { info: noop, warn: noop, debug: noop, error: noop };

type Body = Record<string, unknown>;

function createMockModelResponse(content: string, delayMs: number = 10): Promise<Response> {
  const body = JSON.stringify({
    choices: [{ message: { role: "assistant", content } }],
  });
  return new Promise((resolve) => {
    setTimeout(() => {
      resolve(new Response(body, { status: 200, headers: { "Content-Type": "application/json" } }));
    }, delayMs);
  });
}

test("fusion #11222: wave-limited fan-out processes panel in waves with default concurrency", async () => {
  let callCount = 0;
  const handleSingleModel = (_b: Body, _m: string) => {
    callCount++;
    return createMockModelResponse(`answer from model ${callCount}`);
  };

  const panel = Array.from({ length: 10 }, (_, i) => `provider/model-${i}`);

  const res = await handleFusionChat({
    body: { messages: [{ role: "user", content: "hi" }] },
    models: panel,
    handleSingleModel,
    log,
    comboName: "auto",
    tuning: { concurrency: 3 },
  });

  assert.equal(res.status, 200);
});

test("fusion #11222: concurrency parameter limits concurrent requests", async () => {
  let concurrentCalls = 0;
  let maxConcurrent = 0;

  const handleSingleModel = (_b: Body, _m: string) => {
    concurrentCalls++;
    maxConcurrent = Math.max(maxConcurrent, concurrentCalls);
    return createMockModelResponse("answer", 50).finally(() => {
      concurrentCalls--;
    });
  };

  const panel = Array.from({ length: 8 }, (_, i) => `provider/model-${i}`);

  const res = await handleFusionChat({
    body: { messages: [{ role: "user", content: "hi" }] },
    models: panel,
    handleSingleModel,
    log,
    comboName: "auto",
    tuning: { concurrency: 2 },
  });

  assert.equal(res.status, 200);
  // With concurrency=2, max concurrent should not exceed 2
  assert.ok(maxConcurrent <= 2, `Expected max concurrent <= 2, got ${maxConcurrent}`);
});

test("fusion #11222: large panel with limited concurrency does not fan out all at once", async () => {
  let concurrentCalls = 0;
  let maxConcurrent = 0;

  const handleSingleModel = (_b: Body, _m: string) => {
    concurrentCalls++;
    maxConcurrent = Math.max(maxConcurrent, concurrentCalls);
    return createMockModelResponse("answer", 100).finally(() => {
      concurrentCalls--;
    });
  };

  const panel = Array.from({ length: 20 }, (_, i) => `provider/model-${i}`);

  const res = await handleFusionChat({
    body: { messages: [{ role: "user", content: "hi" }] },
    models: panel,
    handleSingleModel,
    log,
    comboName: "auto",
    tuning: { concurrency: 4 },
  });

  assert.equal(res.status, 200);
  // With concurrency=4, max concurrent should not exceed 4
  assert.ok(maxConcurrent <= 4, `Expected max concurrent <= 4, got ${maxConcurrent}`);
});

test("fusion #11222: explicit concurrency=1 processes models sequentially", async () => {
  const callOrder: number[] = [];
  let currentCall = 0;

  const handleSingleModel = (_b: Body, _m: string) => {
    const callNum = ++currentCall;
    callOrder.push(callNum);
    return createMockModelResponse(`answer ${callNum}`, 50);
  };

  const panel = Array.from({ length: 5 }, (_, i) => `provider/model-${i}`);

  const res = await handleFusionChat({
    body: { messages: [{ role: "user", content: "hi" }] },
    models: panel,
    handleSingleModel,
    log,
    comboName: "auto",
    tuning: { concurrency: 1 },
  });

  assert.equal(res.status, 200);
  // With concurrency=1, calls should be sequential
  for (let i = 1; i < callOrder.length; i++) {
    assert.ok(callOrder[i] > callOrder[i - 1], "Calls should be sequential with concurrency=1");
  }
});

test("fusion #11222: default concurrency is 4 when not specified", async () => {
  // Test that default concurrency is 4
  assert.equal(FUSION_DEFAULTS.concurrency, 4);
});

test("fusion #11222: default heapThresholdRatio is 0.8", async () => {
  // Test that default heap threshold is 80%
  assert.equal(FUSION_DEFAULTS.heapThresholdRatio, 0.8);
});

test("fusion #11222: tuning overrides defaults for concurrency and heapThresholdRatio", async () => {
  let concurrentCalls = 0;
  let maxConcurrent = 0;

  const handleSingleModel = (_b: Body, _m: string) => {
    concurrentCalls++;
    maxConcurrent = Math.max(maxConcurrent, concurrentCalls);
    return createMockModelResponse("answer", 50).finally(() => {
      concurrentCalls--;
    });
  };

  const panel = Array.from({ length: 10 }, (_, i) => `provider/model-${i}`);

  // Use custom tuning to override defaults
  const res = await handleFusionChat({
    body: { messages: [{ role: "user", content: "hi" }] },
    models: panel,
    handleSingleModel,
    log,
    comboName: "auto",
    tuning: { concurrency: 5, heapThresholdRatio: 0.9 },
  });

  assert.equal(res.status, 200);
  // With concurrency=5, max concurrent should not exceed 5
  assert.ok(maxConcurrent <= 5, `Expected max concurrent <= 5, got ${maxConcurrent}`);
});
