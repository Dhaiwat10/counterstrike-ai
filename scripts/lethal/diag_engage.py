"""Per-step engagement diagnostics: how fast does an agent flick, how well does it track, how does it fire.

Plays aim-arena rounds (enemy placed in view) or real duels with any agent -- a checkpoint (pixels only, delayed frames)
or a scripted oracle that reads the true game state `delay` late (the reference for what is possible under the same
delay, turn cap and action bins) -- and logs every agent step from the true game state (scoring only):
signed aim error to the enemy's chest, the turn chosen, fire, damage, the enemy's angular speed across the view.

    PYTHONPATH=$PWD .venv/bin/python scripts/lethal/diag_engage.py --agent CKPT.pt --mode strafe --rounds 60 --out a.json
    PYTHONPATH=$PWD .venv/bin/python scripts/lethal/diag_engage.py --agent oracle:lead=1,fire=hold --mode strafe ...

Modes: strafe = aim arena, passive bot strafing left/right (pure tracking + time to kill, nobody shoots back)
       arena  = aim arena, normal YaPB bot (moves, shoots back)
       still  = aim arena, frozen passive bot (pure flick + fire rate)
       shooter[:D] = aim arena, the scripted strafing shooter (strafes, stops, taps back; difficulty D, default 0+1+2)
       botN   = real duel from the spawns against the roaming YaPB bot of difficulty N (contact = first line of sight)
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np

from cs16env import CS16Env, SCENARIOS
from cs16env.env import PITCH_TABLE, YAW_TABLE
from train.ppo import round_seconds


class Oracle:
    """Scripted aimer on true positions seen `env.delay_steps` late (knows its own view now, same bins and turn cap).
    lead=1: extrapolates the delayed position with the delayed velocity over the delay (what a tracker must learn).
    fire: tapN = one step of fire then N steps of pause; hold = hold fire while on target; burstA-B = A steps on, B off.
    comp: pull the view down by this many degrees per consecutive firing step (spray control), released when not firing."""

    def __init__(self, env, lead=0, fire="tap3", comp=0.0, tol=1.0, dz=0.0, tolp=None):
        self.env, self.lead, self.fire, self.comp, self.tol = env, int(lead), fire, float(comp), float(tol)
        self.dz = float(dz)                    # aim point: units above the chest point (origin + 10); ~8-13 = head
        self.tolp = float(tolp) if tolp is not None else None  # vertical fire tolerance in units (default 14 x tol)

    def reset(self):
        self.hist = collections.deque(maxlen=64)
        self.since, self.burst, self.pulled = 99, 0, 0.0

    def act(self, obs):
        env, s = self.env, self.env.bridge.state
        me = env._me(s)
        foes = [np.array(p.origin, np.float64) for k, p in enumerate(s.players) if k != s.playernum and p.connected and p.alive]
        self.hist.append(foes[0] if foes else None)
        a = np.zeros(9, dtype=np.int64)
        a[0], a[1] = len(YAW_TABLE) // 2, len(PITCH_TABLE) // 2
        D = env.delay_steps
        i = len(self.hist) - 1 - D
        past = self.hist[max(0, i)]
        if past is None or not me.alive:
            self.since += 1
            self.burst = 0
            return a
        tgt = past.copy()
        if self.lead and i >= 1 and self.hist[i - 1] is not None:
            v = past - self.hist[i - 1]          # units per agent step, as seen in the delayed frames
            if np.linalg.norm(v) < 40.0:         # (a teleport between rounds is not a velocity)
                tgt = past + v * (D + 1)         # where it will be when this turn has been made
        eye = np.array(me.origin, np.float64) + (0.0, 0.0, 17.0)
        d = tgt + (0.0, 0.0, 10.0 + self.dz) - eye
        dist = float(np.linalg.norm(d))
        yaw = math.degrees(math.atan2(d[1], d[0]))
        pitch = -math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        dy = (yaw - s.viewangles[1] + 180.0) % 360.0 - 180.0
        dp = pitch + self.pulled - s.viewangles[0]
        a[0] = int(np.argmin(np.abs(YAW_TABLE - dy)))
        a[1] = int(np.argmin(np.abs(-PITCH_TABLE - dp)))
        on = abs(dy) < max(0.4, self.tol * math.degrees(math.atan2(10.0, dist))) and abs(dp - self.pulled) < max(0.3, math.degrees(math.atan2(self.tolp if self.tolp is not None else 14.0 * self.tol, dist)))
        f = self.fire
        if f == "hold":
            shoot = on
        elif f.startswith("tap"):
            shoot = on and self.since >= int(f[3:])
        else:  # burstA-B
            A, B = (int(x) for x in f[5:].split("-"))
            shoot = on and ((0 < self.burst < A) or self.since >= B)
        if shoot:
            a[4] = 1
            self.since, self.burst = 0, self.burst + 1
            self.pulled = min(self.pulled + self.comp, 6.0)
        else:
            self.since += 1
            self.burst = 0
            self.pulled = max(0.0, self.pulled - 0.5)
        return a


def make_agent(spec, env=None, device="mps", fire_p=None):
    if spec.startswith("oracle"):
        kw = {}
        if ":" in spec:
            for part in spec.split(":", 1)[1].split(","):
                k, v = part.split("=")
                kw[k] = v if k == "fire" else float(v)
        return lambda e: Oracle(e, **kw), (640, 480)
    from train.eval_agent import TorchAgent
    ag = TorchAgent(spec, temperature=0.0, device=device, fire_p=fire_p)
    return (lambda e: ag), ag.res


def build_env(mode, side, res, delay, ex_interp, max_dist, min_dist, strafe_speed):
    duel_kind = next((k for k in ("bot", "peek", "hold", "jig", "steps") if mode.startswith(k)), None)
    if duel_kind:
        diff = 0 if duel_kind == "steps" else int(mode[len(duel_kind):])
        scn = dataclasses.replace(SCENARIOS["duel_aimmap"], human_team=side, bot_difficulty=diff)
        env = CS16Env(scn, width=res[0], height=res[1], reaction_delay=delay, ex_interp=ex_interp or None)
        env.duel_bot_mode = {"bot": "normal", "peek": "peek", "jig": "peek", "hold": "hold", "steps": "hold"}[duel_kind]
        if duel_kind == "steps":
            env.hold_steps_frac = 1.0
        if duel_kind == "jig":   # the scripted peeker that strafes back and forth on every peek
            env.peek_jiggle = 1.0
        env.aim_terms_los_only = True
        env.duel_random_spawn = False
        env.enable_nav(goal_mode="side")  # line-of-sight traces only; the agent never sees info
        return env, True
    scn = dataclasses.replace(SCENARIOS["aim_aimmap"], human_team=side)
    env = CS16Env(scn, width=res[0], height=res[1], reaction_delay=delay, ex_interp=ex_interp or None)
    env.set_bot_level({"strafe": 1, "arena": 3, "still": 0, "shooter": 4}[mode.split(":")[0]])
    if ":" in mode:  # shooter:2 = the strafing shooter at difficulty 2 only
        env.strafe_diffs = tuple(int(x) for x in mode.split(":")[1].split("+"))
    env.arena_max_dist, env.arena_min_dist = max_dist, min_dist
    env.arena_band_frac = 1.0 if min_dist > 0 else 0.0
    env.arena_min_offset, env.arena_max_offset, env.arena_review_frac = 15.0, 45.0, 0.0
    env.episode_seconds = round_seconds(1050.0)
    env.no_contest_after = 0.5 if mode == "arena" else 0.0
    return env, False


def enemy_of(s):
    for k, p in enumerate(s.players):
        if k != s.playernum and p.connected:
            return k, p
    return None, None


def run(spec, mode, side, rounds, delay, ex_interp, seed, max_dist=1050.0, min_dist=0.0, steps_path="", strafe_speed=None,
        device="mps", fire_p=None):
    from cs16env.nav import MAP_SPAWNS
    factory, res = make_agent(spec, device=device, fire_p=fire_p)
    env, duel = build_env(mode, side, res, delay, ex_interp, max_dist, min_dist, strafe_speed)
    line = MAP_SPAWNS["aim_map"][side]
    agent = factory(env)
    dt = env.tick * env.repeat
    fp = open(steps_path, "w") if steps_path else None
    R = []
    t0 = time.time()
    try:
        obs, info = env.reset(seed=seed)
        n = 0
        while n < rounds:
            agent.reset()
            rows = []
            done = False
            k = 0
            prev_bear = None
            ehp0 = None
            while not done:
                s0 = env.bridge.state
                lab0 = env._aux_label(s0, with_dist=True)  # the true error the action is taken from (scoring only)
                act = agent.act(obs)
                obs, _, term, trunc, info = env.step(act)
                done = term or trunc
                k += 1
                s = env.bridge.state
                me = env._me(s)
                _, ep = enemy_of(s)
                lab = env._aux_label(s, with_dist=True)
                bear = float(lab[0]) + float(s.viewangles[1])  # world bearing of the enemy from the agent
                w = 0.0 if prev_bear is None else ((bear - prev_bear + 180.0) % 360.0 - 180.0) / dt
                prev_bear = bear
                los = bool(info.get("los")) if duel else True
                adv = (float(me.origin[1]) - line["line_y"]) * line["toward"] if (duel and me.alive) else -999.0
                if ehp0 is None and ep is not None:
                    ehp0 = 100
                rows.append(dict(t=round(k * dt, 2), los=int(los), dy0=round(float(lab0[0]), 2), dp0=round(float(lab0[1]), 2),
                                 dy=round(float(lab[0]), 2), dp=round(float(lab[1]), 2), dist=round(float(lab[3])),
                                 yaw=float(YAW_TABLE[act[0]]), pitch=float(PITCH_TABLE[act[1]]), fire=int(act[4]),
                                 dmg=int(info["damage"]), hp=int(me.health), w=round(w, 1), adv=round(adv),
                                 spd=round(math.hypot(float(s.velocity[0]), float(s.velocity[1])))))
            if info.get("no_contest"):
                obs, info = env.reset()
                continue
            n += 1
            res_ = "win" if info["kills"] > 0 else "loss" if info["deaths"] > 0 else "timeout"
            R.append(dict(result=res_, rows=rows))
            if fp is not None:
                fp.write(json.dumps(dict(round=n, result=res_, rows=rows)) + "\n")
                fp.flush()
            if n < rounds:
                obs, info = env.reset()
    finally:
        env.close()
        if fp is not None:
            fp.close()
    out = summarize(R, dt, delay)
    out.update(agent=spec, mode=mode, side=side, rounds=rounds, delay_ms=int(round(delay * 1000)), seed=seed,
               max_dist=max_dist, min_dist=min_dist, wall_s=round(time.time() - t0, 1))
    return out


def _med(x):
    return round(float(np.median(x)), 3) if len(x) else None


def _mean(x):
    return round(float(np.mean(x)), 3) if len(x) else None


def summarize(R, dt, delay):
    """All times are from CONTACT (first step with line of sight; the round start in the arena)."""
    acq, shot, hit, kill, kill_from_hit = [], [], [], [], []
    fire_steps = dmg_total = 0
    runs, pauses = [], []
    on_fire = on_n = 0
    trk_err, trk_err_mov, trk_err_still, lag_signed = [], [], [], []
    flick_gain = []
    fire_err = []
    big_used = big_n = 0
    wins = losses = 0
    hit_steps = 0
    no_contact = timeout_contact = opening_past = 0
    for r in R:
        rows = r["rows"]
        wins += r["result"] == "win"
        losses += r["result"] == "loss"
        c = next((i for i, x in enumerate(rows) if x["los"]), None)
        opening_past += any(x.get("adv", -999) > 0 for x in (rows if c is None else rows[:c]))
        if r["result"] == "timeout":
            no_contact += c is None
            timeout_contact += c is not None
        if c is None:
            continue
        t_c = rows[c]["t"] - dt
        seg = rows[c:]
        a = next((x["t"] - t_c for x in seg if math.hypot(x["dy"], x["dp"]) < 2.0), None)
        sh = next((x["t"] - t_c for x in seg if x["fire"]), None)
        d0 = rows[c - 1]["dmg"] if c > 0 else 0
        h = next((x["t"] - t_c for x in seg if x["dmg"] > d0), None)
        if a is not None:
            acq.append(a)
        if sh is not None:
            shot.append(sh)
        if h is not None:
            hit.append(h)
        if r["result"] == "win":
            kill.append(seg[-1]["t"] - t_c)
            if h is not None:
                kill_from_hit.append(seg[-1]["t"] - t_c - h)
        # fire pattern
        run_len = pause = 0
        started = False
        pd = d0
        for x in seg:
            if x["fire"]:
                fire_steps += 1
                fire_err.append(math.hypot(x["dy0"], x["dp0"]))
                if run_len == 0 and started:
                    pauses.append(pause)
                run_len += 1
                pause = 0
                started = True
            else:
                if run_len:
                    runs.append(run_len)
                run_len = 0
                pause += 1
            if x["dmg"] > pd:
                hit_steps += 1
            pd = x["dmg"]
            # on target at the moment of the decision (true error, chest box by distance)
            tol_y = max(0.4, math.degrees(math.atan2(10.0, max(1.0, x["dist"]))))
            tol_p = max(0.4, math.degrees(math.atan2(14.0, max(1.0, x["dist"]))))
            if x["los"] and abs(x["dy0"]) < tol_y and abs(x["dp0"]) < tol_p:
                on_n += 1
                on_fire += x["fire"]
        if run_len:
            runs.append(run_len)
        dmg_total += seg[-1]["dmg"] - d0
        # tracking: after the first acquisition, the yaw error left at the end of each step
        if a is not None:
            ia = next(i for i, x in enumerate(seg) if math.hypot(x["dy"], x["dp"]) < 2.0)
            for x in seg[ia + 1:-1]:
                if not x["los"]:
                    continue
                e = abs(x["dy"])
                trk_err.append(e)
                if abs(x["w"]) > 5.0:
                    trk_err_mov.append(e)
                    lag_signed.append(x["dy"] * (1 if x["w"] > 0 else -1))  # > 0: the crosshair trails the target
                else:
                    trk_err_still.append(e)
        # flick: steps before acquisition with a big error -- what share of the error does one step remove?
        for x in seg:
            e0 = abs(x["dy0"])
            if e0 >= 12.0 and x["los"]:
                big_n += 1
                g = (x["yaw"] * (1 if x["dy0"] > 0 else -1)) / min(e0, 48.0)
                flick_gain.append(g)
                big_used += g > 0.6
    n = max(1, len(R))
    pr = np.array(runs) if runs else np.zeros(1)
    return dict(
        n=len(R), win_rate=round(wins / n, 3), loss_rate=round(losses / n, 3), won=int(wins), lost=int(losses),
        no_contact=round(no_contact / n, 3), timeout_contact=round(timeout_contact / n, 3), opening_past=round(opening_past / n, 3),
        t_acquire_s=_med(acq), t_first_shot_s=_med(shot), t_first_hit_s=_med(hit), t_kill_s=_med(kill),
        t_kill_mean_s=_mean(kill), t_hit_to_kill_s=_med(kill_from_hit),
        t_kill_p75_s=round(float(np.percentile(kill, 75)), 3) if kill else None,
        fire_steps_per_round=round(fire_steps / n, 2), dmg_per_fire_step=round(dmg_total / max(1, fire_steps), 2),
        hit_steps_per_fire_step=round(hit_steps / max(1, fire_steps), 3),
        fire_run_mean=round(float(pr.mean()), 2), fire_run_1=round(float((pr == 1).mean()), 3),
        fire_run_ge3=round(float((pr >= 3).mean()), 3), pause_med=_med(pauses),
        fire_when_on_target=round(on_fire / max(1, on_n), 3), on_target_steps_per_round=round(on_n / n, 2),
        fire_err_med_deg=_med(fire_err), fire_err_gt2_frac=round(float(np.mean(np.array(fire_err) > 2.0)), 3) if fire_err else None,
        track_err_deg=_mean(trk_err), track_err_moving_deg=_mean(trk_err_mov), track_err_still_deg=_mean(trk_err_still),
        track_lag_deg=_mean(lag_signed), track_moving_steps=len(trk_err_mov),
        flick_gain_mean=_mean(flick_gain), flick_fast_frac=round(big_used / max(1, big_n), 3), flick_steps=big_n,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, help="checkpoint path, or oracle[:lead=1,fire=tap3|hold|burst3-2,comp=0.3,tol=1]")
    ap.add_argument("--mode", default="strafe", help="strafe | arena | still | bot0..bot4")
    ap.add_argument("--side", default="T", choices=("T", "CT"))
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--delay", type=float, default=0.16)
    ap.add_argument("--ex-interp", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=7001)
    ap.add_argument("--max-dist", type=float, default=1050.0)
    ap.add_argument("--min-dist", type=float, default=0.0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--fire-p", default=None, help="greedy fire rule: a threshold on P(fire) (default 0.5 = argmax) or 'sample'")
    ap.add_argument("--out", default="")
    ap.add_argument("--steps", default="")
    a = ap.parse_args()
    res = run(a.agent, a.mode, a.side, a.rounds, a.delay, a.ex_interp, a.seed, a.max_dist, a.min_dist, a.steps, device=a.device, fire_p=a.fire_p)
    res["fire_p"] = a.fire_p
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
