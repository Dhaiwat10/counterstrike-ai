import assert from "node:assert/strict";
import { test } from "node:test";
import { createServer } from "vite";

const vite = await createServer({
  configFile: false,
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
const { CoverMovement, MovementRecovery } = await vite.ssrLoadModule("/src/bot/movementRecovery.ts")
  .finally(() => vite.close());

const still = new Uint8Array(96);
const moved = new Uint8Array(96).fill(80);

test("cover holds at the opening and requires recent repeated visual responses", () => {
  const cover = new CoverMovement();
  for (let i = 0; i < 100; i++) assert.equal(cover.useAdvance(i < 20), false);
  assert.equal(cover.useAdvance(true), false);
  for (let i = 0; i < 16; i++) assert.equal(cover.useAdvance(false), false);
  assert.equal(cover.useAdvance(true), false);
  assert.equal(cover.useAdvance(true), true);
  for (let i = 1; i < 35; i++) assert.equal(cover.useAdvance(false), true);
  assert.equal(cover.useAdvance(false), false);
  cover.reset();
  for (let i = 0; i < 100; i++) assert.equal(cover.useAdvance(true), false);
  assert.equal(cover.useAdvance(false), true);
  cover.reset();
  assert.equal(cover.useAdvance(false), false);
});

test("slow repeated rocking triggers recovery, occasional course changes do not", () => {
  const recovery = new MovementRecovery();
  for (let i = 0; i <= 50; i++) {
    const direction = 1 + Math.floor(i / 6) % 2;
    assert.equal(recovery.step(still, direction, 0, 2), i === 50 ? 2 : 0);
  }
  recovery.reset();
  for (let i = 0; i <= 50; i++) {
    // A couple of corrections during mostly one-way movement.
    assert.equal(recovery.step(still, i === 4 || i === 12 ? 2 : 1, i > 26 ? 1 : 0, 2), 0);
  }
});

test("lateral rocking is detected but steady strafing is left alone", () => {
  const recovery = new MovementRecovery();
  for (let i = 0; i < 100; i++) assert.equal(recovery.step(still, 0, 1, 2), 0);
  recovery.reset();
  for (let i = 0; i < 50; i++) {
    // The policy alternates left/right with a neutral step in between.
    const side = i % 2 ? 0 : 1 + (i / 2) % 2;
    assert.equal(recovery.step(still, 0, side, 2), 0);
  }
  assert.equal(recovery.step(still, 0, 2, 2), 2);
});

function beginEscape(side = 1) {
  const recovery = new MovementRecovery();
  for (let i = 0; i < 50; i++) assert.equal(recovery.step(still, 1 + i % 2, 0, side), 0);
  assert.equal(recovery.step(still, 1, 0, side), side);
  return recovery;
}

test("a changed view earns a bounded advance before the policy can retrace its path", () => {
  for (const side of [1, 2]) {
    const recovery = beginEscape(side);
    // The model wants to undo the sidestep. The first four observations are delayed.
    const move = view => recovery.step(view, 0, 3 - side, 3 - side);
    for (let i = 1; i < 12; i++) assert.equal(move(i <= 4 ? still : moved), side);
    for (let i = 0; i < 8; i++) assert.equal(move(moved), "advance");
    assert.equal(recovery.step(moved, 1, side, side), 0);
    for (let i = 1; i < 12; i++) assert.equal(move(moved), "release");
    assert.equal(move(moved), 0);
  }
});

test("a blocked sidestep or small camera jitter never triggers an advance", () => {
  const recovery = beginEscape();
  const jitter = new Uint8Array(still.length).fill(4);
  for (let i = 1; i < 25; i++) assert.equal(recovery.step(jitter, 1, 0, 1), 1);
  assert.equal(recovery.step(jitter, 1, 0, 1), 0);
});

test("a stall spanning windows is caught even if its final action is diagonal", () => {
  const recovery = new MovementRecovery();
  // Only 13 movement decisions by the first check, then 22 by the next.
  for (let i = 0; i < 60; i++) assert.equal(recovery.step(still, i < 38 ? 0 : 1 + i % 2, 0, 2), 0);
  assert.equal(recovery.step(still, 1, 1, 2), 2);
});

test("one or two neutral decisions between opposite directions do not strand the bot", () => {
  const recovery = beginEscape();
  for (let i = 0; i < 3; i++) {
    assert.equal(recovery.step(still, 0, 0, 1), 1);
    assert.equal(recovery.step(still, 0, 0, 1), 1);
    assert.equal(recovery.step(still, 0, 2, 1), 1);
  }
});

test("deliberate stops and round resets cancel all phases without resuming", () => {
  for (const steps of [5, 14, 27]) {
    for (const reset of [false, true]) {
      const recovery = beginEscape();
      for (let i = 0; i < steps; i++) recovery.step(moved, 1, 0, 1);
      if (reset) recovery.reset();
      else {
        recovery.step(moved, 0, 0, 1);
        recovery.step(moved, 0, 0, 1);
        assert.equal(recovery.step(moved, 0, 0, 1), 0);
      }
      assert.equal(recovery.step(moved, 1, 2, 1), 0);
    }
  }
});

test("only sustained reversals against a stationary view produce a bounded sidestep", () => {
  const recovery = new MovementRecovery();
  const still = new Uint8Array(96);
  const changed = new Uint8Array(96).fill(160);
  for (let i = 0; i < 120; i++) {
    assert.equal(recovery.step(still, 0, 0, 1), 0, "holding position");
  }
  for (let i = 0; i < 120; i++) {
    assert.equal(recovery.step(still, 1, 0, 1), 0, "no reversals");
  }
  recovery.reset();
  for (let i = 0; i < 120; i++) {
    const view = Math.floor(i / 10) % 2 ? changed : still;
    assert.equal(recovery.step(view, 1 + i % 2, 0, 1), 0, "scene is changing");
  }
  for (const direction of [1, 2]) {
    recovery.reset();
    for (let i = 0; i < 50; i++) assert.equal(recovery.step(still, 1 + i % 2, 0, direction), 0);
    assert.equal(recovery.step(still, 1, 0, direction), direction);
    if (direction === 1) recovery.reset(); // new round clears a pending sidestep
    else for (let i = 0; i < 24; i++) assert.equal(recovery.step(still, 1, 0, 1), direction);
    assert.equal(recovery.step(still, 0, 0, direction), 0);
  }
  for (let i = 0; i < 49; i++) assert.equal(recovery.step(still, 1 + i % 2, 0, 2), 0);
  assert.equal(recovery.step(still, 2, 0, 2), 1, "try the other direction on a repeat stall");
});
