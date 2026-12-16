import assert from "node:assert/strict";
import { test } from "node:test";
import { createServer } from "vite";

const vite = await createServer({
  configFile: false,
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
const { CoverMovement, HeadingRecovery, MovementRecovery, PeekTiming } = await vite.ssrLoadModule("/src/bot/movementRecovery.ts")
  .finally(() => vite.close());

const still = new Uint8Array(96);
const moved = new Uint8Array(96).fill(80);

test("cover holds at the opening and requires recent repeated visual responses", () => {
  const cover = new CoverMovement();
  for (let i = 0; i < 100; i++) assert.equal(cover.useAdvance(i < 20), false);
  assert.equal(cover.useAdvance(true), false);
  for (let i = 0; i < 16; i++) assert.equal(cover.useAdvance(false), false);
  assert.equal(cover.useAdvance(true), false);
  assert.equal(cover.useAdvance(true), false); // two adjacent responses
  assert.equal(cover.useAdvance(false), false);
  assert.equal(cover.useAdvance(false), false);
  assert.equal(cover.useAdvance(true), true);
  for (let i = 1; i < 30; i++) assert.equal(cover.useAdvance(false), true);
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

test("continuous rocking at 15 Hz counts, but a pause clears pending and active recovery", t => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const recovery = new MovementRecovery();
  const rock = (i, elapsed = 66) => {
    now += elapsed;
    return recovery.step(still, 1 + i % 2, 0, 2);
  };
  for (let i = 0; i < 50; i++) assert.equal(rock(i), 0);
  assert.equal(rock(50), 2);
  assert.equal(rock(51, 1000), 0);
  for (let i = 52; i < 101; i++) assert.equal(rock(i), 0);
  assert.equal(rock(101, 300), 0);
  for (let i = 102; i < 151; i++) assert.equal(rock(i), 0);
  assert.equal(rock(151), 2);
  recovery.reset();
  for (let i = 0; i <= 50; i++) assert.equal(rock(i, 90), 0);
});

test("one short sidestep breaks a prolonged fixed view, without interrupting a scan", t => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const recovery = new MovementRecovery();
  function wait(view = still, side = 0) {
    now += 50;
    return recovery.step(view, 0, side, 2);
  }
  for (let i = 0; i < 300; i++) assert.equal(wait(i % 40 < 20 ? still : moved), 0);
  recovery.reset();
  for (let i = 0; i < 129; i++) assert.equal(wait(), 0);
  for (let i = 0; i < 10; i++) assert.equal(wait(), 2);
  for (let i = 0; i < 250; i++) assert.equal(wait(), 0);
  // A new decision re-arms the check, and the model can always take over.
  assert.equal(wait(still, 1), 0);
  for (let i = 0; i < 129; i++) assert.equal(wait(), 0);
  assert.equal(wait(), 2);
  assert.equal(wait(still, 1), 0);
  assert.equal(wait(), 0);
  now += 7000;
  assert.equal(wait(), 0);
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

test("a sidestep the policy still wants continues without rocking forward and back", () => {
  for (const side of [1, 2]) {
    const recovery = beginEscape(side);
    for (let i = 1; i < 12; i++) assert.equal(recovery.step(moved, 1, side, side), side);
    for (let i = 0; i < 12; i++) assert.equal(recovery.step(moved, 1 + i % 2, side, side), side);
    assert.equal(recovery.step(moved, 2, side, side), 0);
  }
});

test("losing lateral agreement ends the sidestep immediately without a queued advance", () => {
  for (const [forward, side, expected] of [[0, 0, 0], [2, 0, 0], [1, 2, "release"]]) {
    const recovery = beginEscape();
    for (let i = 1; i < 14; i++) assert.equal(recovery.step(moved, 1, 1, 1), 1);
    assert.equal(recovery.step(moved, forward, side, 1), expected);
    assert.equal(recovery.step(moved, 1, 1, 1), 0);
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

function headingSequence(t) {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const heading = new HeadingRecovery();
  const step = (yaw = 0, response = false, ms = 50) => {
    now += ms;
    return heading.step(yaw, response);
  };
  const turnAway = () => {
    for (const yaw of [48, 48, 24, 0, 0, 0, 0, 0]) assert.equal(step(yaw), yaw);
  };
  return { heading, step, turnAway };
}

test("brief looks pass through, sustained turns return to the opening lane", t => {
  const { heading, step, turnAway } = headingSequence(t);
  turnAway();
  assert.equal(step(-24, false, 49), -24); // 299 ms, now at 96 degrees
  for (let i = 0; i < 8; i++) assert.equal(step(), 0);
  heading.reset();
  turnAway();
  assert.equal(step(16), -8); // 112 degrees
  assert.equal(step(-24), -24); // let the policy return at its own pace
  for (let i = 0; i < 5; i++) assert.equal(step(-.25), -8); // 48 degrees
  for (let i = 0; i < 6; i++) assert.equal(step(), -4); // 24 degrees
  assert.equal(step(4), 4);
});

test("a policy response overrides recovery immediately and for one second", t => {
  const { step, turnAway } = headingSequence(t);
  turnAway();
  assert.equal(step(), -8);
  assert.equal(step(8, true), 8);
  for (let i = 1; i < 20; i++) assert.equal(step(), 0);
  assert.equal(step(), -8);
});

test("heading wraps at 180 degrees, pauses clear dwell and rounds reset orientation", t => {
  const { heading, step } = headingSequence(t);
  for (const sign of [1, -1]) {
    for (let i = 0; i < 4; i++) assert.equal(step(48 * sign), 48 * sign);
    for (let i = 0; i < 4; i++) assert.equal(step(), 0);
    assert.equal(step(), 8 * sign); // 192 degrees wraps to -168
    assert.equal(step(0, false, 5000), 0);
    for (let i = 0; i < 5; i++) assert.equal(step(), 0);
    assert.equal(step(), 8 * sign);
    heading.reset();
    for (let i = 0; i < 8; i++) assert.equal(step(), 0);
  }
});

test("sideways reveals settle for one observation delay without forcing a reversal", t => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const peek = new PeekTiming();
  function frame(x, side = 1, yaw = 0, delay = 4) {
    now += 40;
    const view = new Uint8Array(80 * 60 * 3);
    for (let y = 0; y < 60; y++) view.fill(120, 3 * (80 * y + x), 3 * (80 * y + 80));
    return peek.shouldPause(view, 80, side, yaw, delay);
  }
  for (const side of [1, 2]) {
    peek.reset();
    const dir = side === 1 ? 1 : -1;
    for (const x of [0, 2, 4, 8]) assert.equal(frame(40 + dir * x, side), false);
    for (let i = 0; i < 4; i++) assert.equal(frame(40 + dir * 16, side), true);
    assert.equal(frame(40 + dir * 16, side), false);
  }
  for (const cancel of [0, 2]) {
    peek.reset();
    for (const x of [40, 42, 44, 48, 56]) frame(x);
    assert.equal(frame(56, cancel), false);
  }
  peek.reset();
  for (let i = 0; i < 32; i++) assert.equal(frame(40), false);
  for (const x of [40, 42, 44, 48, 56]) assert.equal(frame(x, 1, 8), false);
  for (const x of [40, 42, 44, 48, 56]) assert.equal(frame(x, 1, 0, 0), false);
});
