// Only models with a separate advance head use this selector. The recurrent
// policy's own visual response is a proxy for contact, not a visibility oracle.
export class CoverMovement {
  private step = 0;
  private firstResponse = -Infinity;
  private lastResponse = -Infinity;
  private advanceUntil = -Infinity;

  reset() {
    this.step = 0;
    this.firstResponse = this.lastResponse = this.advanceUntil = -Infinity;
  }

  useAdvance(response: boolean): boolean {
    const now = this.step++;
    if (response) {
      // Require evidence spanning a full 160 ms observation delay. A pair
      // of adjacent responses to the same glimpse is not enough to commit.
      if (now - this.lastResponse > 15) this.firstResponse = now;
      if (now - this.firstResponse >= 4) this.advanceUntil = now + 30;
      this.lastResponse = now;
    }
    return now >= 100 && now < this.advanceUntil;
  }
}

// Logistic stall detector fitted on 783 windows from 22 local aim_map rounds.
// Offline labels used displacement <48 units. Runtime sees only delayed pixels and
// policy actions. Weights follow the feature order in step(), intercept first.
const WEIGHTS = [-1.44153, 2.20821, 3.19146, 1.91502, -1.28911, -0.59489, -0.8175];

// Sample one channel of every fourth RGB pixel.
function meanDifference(a: Uint8Array, b: Uint8Array): number {
  let difference = 0;
  for (let i = 0; i < a.length; i += 12) difference += Math.abs(a[i] - b[i]);
  return difference / Math.ceil(a.length / 12);
}

// At 25 Hz, look for two seconds of oscillation on either axis against the same view.
// Use only the policy's delayed pixels and actions.
export class MovementRecovery {
  private previous?: Uint8Array;
  private idle?: { view: Uint8Array; since: number; samples: number; sidesteps: number };
  private lastStep = -Infinity;
  private steps = 0;
  private directions: { forward: number; side: number; now: number }[] = [];
  private comparisons: number[] = [];
  private sideways = 0;
  private remaining = 0;
  private neutral = 0;
  private phase: "side" | "follow" | "advance" | "release" = "side";

  reset() {
    this.clearWindow();
    this.idle = undefined;
    this.lastStep = -Infinity;
    this.sideways = this.remaining = this.neutral = 0;
  }

  private clearWindow() {
    this.previous = undefined;
    this.directions.length = this.comparisons.length = 0;
    this.steps = 0;
  }

  // Zero leaves both axes alone. "release" only releases a premature opposite sidestep.
  step(view: Uint8Array, forward: number, side: number, preferredSide: number): number | "advance" | "release" {
    // A pause invalidates both the evidence and any pending movement.
    const now = performance.now();
    if (now - this.lastStep > 250) this.reset();
    this.lastStep = now;
    if (forward || side) this.idle = undefined;
    if (this.remaining > 0) {
      // Alternating directions often includes a brief neutral input. Tolerate
      // up to 80 ms at 25 Hz. Policy reset (including firing) still cancels at once.
      this.neutral = forward || side ? 0 : this.neutral + 1;
      if (this.neutral > 2) {
        this.remaining = 0;
        this.previous = undefined;
        return 0;
      }
      this.remaining--;
      if (this.phase === "follow") {
        if (side === this.sideways) return side;
        this.phase = "release";
      }
      if (this.phase === "release") return side === 3 - this.sideways ? "release" : 0;
      if (this.phase === "advance") {
        if (!this.remaining) {
          this.phase = "release";
          this.remaining = 12;
        }
        return "advance";
      }
      // Recheck after 12 lateral decisions. Allow a full second for a slow start.
      if (this.remaining === 13 || !this.remaining) {
        if (this.previous && meanDifference(view, this.previous) >= 14) {
          // If the policy now wants the same sidestep, keep it lateral while
          // it agrees. Forcing forward here often leads to an immediate retreat.
          const follow = side === this.sideways;
          this.phase = follow ? "follow" : "advance";
          this.remaining = follow ? 12 : 8;
        }
        if (this.phase !== "side" || !this.remaining) this.previous = undefined;
      }
      return this.sideways;
    }

    // Holding an angle and scanning are normal. Only break a prolonged
    // motionless stare, once per uninterrupted run of neutral decisions.
    if (!forward && !side) {
      const idle = this.idle ??= { view, since: now, samples: 0, sidesteps: 0 };
      if (idle.sidesteps) {
        if (idle.sidesteps >= 10) return 0;
        idle.sidesteps++;
        return this.sideways;
      }
      if (++idle.samples % 10 === 0) {
        if (meanDifference(view, idle.view) >= 6) {
          this.idle = undefined;
        } else if (idle.samples >= 120 && now - idle.since >= 6000) {
          this.clearWindow();
          this.sideways = preferredSide;
          idle.sidesteps = 1;
          return this.sideways;
        }
      }
    }

    // Slide by ten decisions. Keep the fitted 50 samples even at a steady 15 Hz.
    this.directions.push({ forward, side, now });
    if (this.directions.length > 50) this.directions.shift();
    if (this.steps++ % 10 !== 0) return 0;
    // Training logs record pixel differences to two decimal places.
    if (this.previous) this.comparisons.push(Number(meanDifference(view, this.previous).toFixed(2)));
    if (this.comparisons.length > 5) this.comparisons.shift();
    this.previous = view;
    if (this.comparisons.length < 5 || (!forward && !side)) return 0;
    if (now - this.directions[0].now > 3500) return 0;
    const similar = this.comparisons.filter(d => d < 14).length;
    // Count diagonals only on the lateral axis. Forward/back wins ties.
    const longitudinal: number[] = [], lateral: number[] = [];
    for (const { forward, side } of this.directions) {
      if (side) lateral.push(side);
      else if (forward) longitudinal.push(forward);
    }
    const dominant = lateral.length > longitudinal.length ? lateral : longitudinal;
    const other = Math.min(lateral.length, longitudinal.length);
    let reversals = 0, last = 0, balance = 0;
    for (const dir of dominant) {
      balance += dir === 1 ? 1 : -1;
      if (last && dir !== last) reversals++;
      last = dir;
    }
    // Ignore sparse input, sustained travel and isolated course corrections.
    if (dominant.length < 15 || reversals < 4 || similar < 2) return 0;
    if (Math.abs(balance) > 0.65 * dominant.length) return 0;
    const clipped = this.comparisons.reduce((sum, d) => sum + Math.min(d, 40), 0);
    const features = [
      1, dominant.length / 50, reversals / 50, similar / 5,
      Math.abs(balance) / 50, clipped / 200, other / 50,
    ];
    const score = features.reduce((sum, x, i) => sum + x * WEIGHTS[i], 0);
    if (score < 0) return 0;
    this.clearWindow();
    // The same direction can lead straight back to the box. Try the other way on recurrence.
    this.sideways = this.sideways ? 3 - this.sideways : preferredSide;
    this.previous = view;
    this.phase = "side";
    this.neutral = 0;
    this.remaining = 24;
    return this.sideways;
  }
}

// Estimate the change from the opening view using our own yaw commands only.
// A short glance is fine. Ease back to the opening lane after a sustained turn away.
export class HeadingRecovery {
  private yaw = 0;
  private awaySince = Infinity;
  private lastStep = -Infinity;
  private responseUntil = -Infinity;
  private correction = 0;

  reset() {
    this.yaw = this.correction = 0;
    this.awaySince = Infinity;
    this.lastStep = this.responseUntil = -Infinity;
  }

  step(proposedYawDegrees: number, response: boolean): number {
    const now = performance.now();
    if (now - this.lastStep > 250) {
      // Time spent paused is not evidence. Keep the current heading.
      this.awaySince = Infinity;
      this.correction = 0;
    }
    this.lastStep = now;
    if (response) this.responseUntil = now + 1000;
    if (now < this.responseUntil || Math.abs(this.yaw) <= 24) {
      this.correction = 0;
    } else if (!this.correction && now - this.awaySince >= 300) {
      this.correction = -Math.sign(this.yaw) * 8;
    }

    // Ease off near the original view. Preserve a faster natural return.
    const turn = Math.abs(this.yaw) <= 48 ? this.correction / 2 : this.correction;
    const applied = turn > 0 ? Math.max(turn, proposedYawDegrees)
      : turn < 0 ? Math.min(turn, proposedYawDegrees) : proposedYawDegrees;
    this.yaw += applied;
    if (this.yaw > 180) this.yaw -= 360;
    if (this.yaw < -180) this.yaw += 360;
    this.awaySince = Math.abs(this.yaw) > 100 ? Math.min(this.awaySince, now) : Infinity;
    return applied;
  }
}

// During a sideways move a nearby vertical edge can slide out of the
// center. Briefly let the delayed frames catch up before moving farther.
export class PeekTiming {
  private side = 0;
  private edge = 0;
  private steps = 0;
  private hold = 0;
  private next = 0;
  private last = -Infinity;

  reset() {
    this.side = this.steps = this.hold = this.next = 0;
    this.last = -Infinity;
  }

  // Zero side cancels a peek, including when the policy chooses to advance.
  shouldPause(view: Uint8Array, width: number, side: number, yaw: number, delay: number): boolean {
    const now = performance.now();
    if (now - this.last > 250) this.reset();
    this.last = now;
    if (!side || side !== this.side || Math.abs(yaw) > 2) {
      this.steps = this.hold = 0;
      this.side = side;
    }
    if (!side || !delay || Math.abs(yaw) > 2) return false;
    if (this.hold) {
      this.hold--;
      return true;
    }
    if (now < this.next) return false;

    // Sample the middle of the screen, excluding HUD and sky. Positive
    // offsets mean the edge is moving right during a left strafe, or vice versa.
    const height = view.length / (3 * width);
    let score = 0, edge = 0;
    for (let x = Math.ceil(width / 8); x < width * 7 / 8; x += 2) {
      let contrast = 0;
      for (let y = Math.floor(height * .3); y < height * .7; y += 3) {
        const i = 3 * (y * width + x) + 1;
        contrast += Math.abs(view[i + 3] - view[i - 3]);
      }
      if (contrast > score) {
        score = contrast;
        edge = (x / width - .5) * (side === 1 ? 1 : -1);
      }
    }
    if (score < height * 3 || this.steps >= 12) this.steps = 0;
    if (!this.steps) {
      if (score >= height * 3 && Math.abs(edge) < .18) {
        this.edge = edge;
        this.steps = 1;
      }
      return false;
    }
    if (++this.steps < 5 || edge < .12 || edge - this.edge < .12) return false;
    this.steps = 0;
    this.hold = Math.min(4, delay) - 1;
    this.next = now + 1000;
    return true;
  }
}
