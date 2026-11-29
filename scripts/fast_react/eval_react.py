"""Self-contained reaction-time & duel/arena evaluator for fast-reaction 160 ms training.

Runs a single exam part (one opponent, one side, one seed) with strict fairness (TorchAgent sees only
delayed RGB pixels + its own action history) and writes a compact JSON summary (plus optional step logs).

Examples:
    PYTHONPATH=$PWD .venv/bin/python scripts/fast_react/eval_react.py \
        --ckpt checkpoints/delay_best/delay160_passed_update29800.pt \
        --opp bot4 --model-side T --rounds 100 --delay 0.16 --ex-interp 0.01 --seed 9100 --out part.json

    PYTHONPATH=$PWD .venv/bin/python scripts/fast_react/eval_react.py \
        --ckpt checkpoints/delay_best/delay160_passed_update29800.pt \
        --opp arena --model-side CT --rounds 300 --delay 0.16 --ex-interp 0.01 --seed 9001 --out arena_ct.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np

from cs16env import CS16Env, SCENARIOS
from cs16env.nav import MAP_SPAWNS
from train.eval_agent import TorchAgent
from train.ppo import round_seconds


def _med(xs):
    return round(float(np.median(xs)), 4) if xs else None


def _aim_err_deg(s, me_i):
    m = s.players[me_i]
    if not m.alive:
        return None
    eye = np.array(m.origin, np.float64) + (0.0, 0.0, 17.0)
    best = None
    for k, p in enumerate(s.players):
        if k == me_i or not p.connected or not p.alive:
            continue
        d = np.array(p.origin, np.float64) + (0.0, 0.0, 10.0) - eye
        yaw = math.degrees(math.atan2(d[1], d[0]))
        pitch = -math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        dy = (yaw - s.viewangles[1] + 180.0) % 360.0 - 180.0
        err = math.hypot(dy, pitch - s.viewangles[0])
        if best is None or err < best:
            best = err
    return best


def run_arena(ckpt: str, side: str, rounds: int, delay: float, ex_interp: float, seed: int,
              temp: float = 0.0, device: str = "mps") -> dict:
    agent = TorchAgent(ckpt, temperature=temp, device=device)
    scn = dataclasses.replace(SCENARIOS["aim_aimmap"], human_team=side)
    env = CS16Env(scn, width=agent.res[0], height=agent.res[1], reaction_delay=delay,
                  ex_interp=ex_interp if ex_interp > 0 else None)
    env.set_bot_level(3)
    env.arena_max_dist = 1050.0
    env.arena_min_offset = 15.0
    env.arena_max_offset = 45.0
    env.arena_review_frac = 0.0
    env.episode_seconds = round_seconds(1050.0)
    env.no_contest_after = 0.5
    env.arena_leash = 0.0

    wins = losses = timeouts = nc = 0
    first_hits = []
    t0 = time.time()
    try:
        obs, info = env.reset(seed=seed)
        done_rounds = 0
        while done_rounds < rounds:
            agent.reset()
            done = False
            while not done:
                act = agent.act(obs)
                obs, _, term, trunc, info = env.step(act)
                done = term or trunc
            if info.get("no_contest"):
                nc += 1
            else:
                done_rounds += 1
                if info["kills"] > 0:
                    wins += 1
                elif info["deaths"] > 0:
                    losses += 1
                else:
                    timeouts += 1
                if info.get("first_hit_time") is not None:
                    first_hits.append(float(info["first_hit_time"]))
            if done_rounds < rounds:
                obs, info = env.reset()
    finally:
        env.close()

    return dict(
        mode="arena", opp="arena", side=side, seed=seed, rounds=rounds, delay_ms=int(round(delay * 1000)),
        ex_interp=ex_interp, ckpt=ckpt, won=wins, lost=losses, no_contact=0, timeout_contact=timeouts,
        no_contest_skipped=nc, win_rate=round(wins / max(1, rounds), 4), opening_past=0.0,
        first_shot_s=None, first_shot_on_angle_s=None, first_shot_moving_s=None,
        first_shot_stopped_s=None, t_to_stop_s=None, first_hit_s=_med(first_hits),
        moving_at_los_frac=None, wall_s=round(time.time() - t0, 1),
    )


def run_duel(ckpt: str, opp: str, side: str, rounds: int, delay: float, ex_interp: float, seed: int,
             enemy_skin: int = 0, temp: float = 0.0, device: str = "mps", steps_path: str = "") -> dict:
    # opp: bot0..bot4 | peek0..peek4 | hold0..hold4 | steps
    if opp == "steps":
        bot_mode, diff, steps_fixed = "hold", 0, True
    elif opp.startswith("bot"):
        bot_mode, diff, steps_fixed = "normal", int(opp[3:]), False
    elif opp.startswith("peek"):
        bot_mode, diff, steps_fixed = "peek", int(opp[4:]), False
    elif opp.startswith("hold"):
        bot_mode, diff, steps_fixed = "hold", int(opp[4:]), False
    else:
        raise ValueError(f"unknown opponent: {opp}")

    agent = TorchAgent(ckpt, temperature=temp, device=device)
    scn = dataclasses.replace(SCENARIOS["duel_aimmap"], human_team=side, bot_difficulty=diff)
    env = CS16Env(scn, width=agent.res[0], height=agent.res[1], reaction_delay=delay,
                  ex_interp=ex_interp if ex_interp > 0 else None)
    env.duel_bot_mode = bot_mode
    env.aim_terms_los_only = True
    env.duel_random_spawn = False
    if steps_fixed:
        env.hold_steps_frac = 1.0
    if enemy_skin > 0:
        env.bot_skin = enemy_skin
    # Enable nav ONLY for its LoS trace (aux[6]/aux[7]); TorchAgent never sees info or nav!
    env.enable_nav(goal_mode="side")

    line = MAP_SPAWNS["aim_map"][side]
    dt = env.tick * env.repeat
    step_fp = open(steps_path, "w") if steps_path else None

    wins = losses = no_contact = timeout_contact = opening_past_n = 0
    shots_all, shots_on, shots_mov, shots_stop, t_stops, first_hits = [], [], [], [], [], []
    contact_n = moving_at_los_n = 0
    t0 = time.time()

    try:
        obs, info = env.reset(seed=seed)
        for rnd in range(1, rounds + 1):
            agent.reset()
            done = False
            saw_los = False
            los0_t = None
            los0_spd = None
            los0_err = None
            shot_dt = None
            stop_dt = None
            crossed_before_los = False
            step_rows = [] if step_fp is not None else None
            k = 0
            while not done:
                act = agent.act(obs)
                obs, _, term, trunc, info = env.step(act)
                done = term or trunc
                k += 1
                s = env.bridge.state
                me = env._me(s)
                t_now = k * dt
                los = bool(info.get("los"))
                spd = math.hypot(float(s.velocity[0]), float(s.velocity[1]))
                adv = (float(me.origin[1]) - line["line_y"]) * line["toward"] if me.alive else -999.0
                if not saw_los and adv > 0.0:
                    crossed_before_los = True
                if los and not saw_los:
                    saw_los = True
                    los0_t = t_now
                    los0_spd = spd
                    los0_err = _aim_err_deg(s, s.playernum)
                if saw_los:
                    elapsed = max(0.0, t_now - los0_t)
                    if shot_dt is None and int(act[4]) == 1:
                        shot_dt = elapsed
                    if stop_dt is None and los0_spd >= 60.0 and spd < 40.0:
                        stop_dt = elapsed
                if step_rows is not None:
                    step_rows.append(dict(
                        t=round(t_now, 2), los=los, spd=round(spd, 1), adv=round(adv, 1),
                        fire=int(act[4]), fwd=int(act[2]), side=int(act[3]),
                        hp=int(me.health), dmg=int(info["damage"]),
                    ))

            if info["kills"] > 0:
                wins += 1
                res = "win"
            elif info["deaths"] > 0:
                losses += 1
                res = "loss"
            elif saw_los:
                timeout_contact += 1
                res = "timeout_contact"
            else:
                no_contact += 1
                res = "no_contact"

            if crossed_before_los:
                opening_past_n += 1
            if saw_los:
                contact_n += 1
                if los0_spd >= 60.0:
                    moving_at_los_n += 1
                if shot_dt is not None:
                    shots_all.append(shot_dt)
                    if los0_err is not None and los0_err < 10.0:
                        shots_on.append(shot_dt)
                    if los0_spd >= 60.0:
                        shots_mov.append(shot_dt)
                    else:
                        shots_stop.append(shot_dt)
                if stop_dt is not None:
                    t_stops.append(stop_dt)
                if info.get("first_hit_time") is not None:
                    first_hits.append(float(info["first_hit_time"]))

            if step_fp is not None:
                step_fp.write(json.dumps(dict(
                    round=rnd, result=res, opp=opp, side=side, saw_los=saw_los,
                    opening_past=crossed_before_los, shot_dt=shot_dt, stop_dt=stop_dt,
                    first_hit_s=info.get("first_hit_time"), steps=step_rows,
                )) + "\n")
                step_fp.flush()

            if rnd < rounds:
                obs, info = env.reset()
    finally:
        if step_fp is not None:
            step_fp.close()
        env.close()

    return dict(
        mode="duel", opp=opp, side=side, seed=seed, enemy_skin=enemy_skin, rounds=rounds,
        delay_ms=int(round(delay * 1000)), ex_interp=ex_interp, ckpt=ckpt,
        won=wins, lost=losses, no_contact=no_contact, timeout_contact=timeout_contact,
        win_rate=round(wins / max(1, rounds), 4),
        opening_past=round(opening_past_n / max(1, rounds), 4),
        first_shot_s=_med(shots_all),
        first_shot_on_angle_s=_med(shots_on),
        first_shot_moving_s=_med(shots_mov),
        first_shot_stopped_s=_med(shots_stop),
        t_to_stop_s=_med(t_stops),
        first_hit_s=_med(first_hits),
        moving_at_los_frac=round(moving_at_los_n / max(1, contact_n), 4) if contact_n else None,
        n_shots=len(shots_all), n_shots_on_angle=len(shots_on), n_shots_moving=len(shots_mov),
        n_shots_stopped=len(shots_stop), n_stops=len(t_stops), n_hits=len(first_hits),
        wall_s=round(time.time() - t0, 1),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--opp", required=True, help="bot0..bot4 | peek0..peek4 | hold0..hold4 | steps | arena")
    ap.add_argument("--model-side", required=True, choices=("T", "CT"))
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--delay", type=float, default=0.16)
    ap.add_argument("--ex-interp", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=9100)
    ap.add_argument("--enemy-skin", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="")
    ap.add_argument("--steps", default="")
    a = ap.parse_args()

    if a.opp == "arena":
        res = run_arena(a.ckpt, a.model_side, a.rounds, a.delay, a.ex_interp, a.seed, a.temp, a.device)
    else:
        res = run_duel(a.ckpt, a.opp, a.model_side, a.rounds, a.delay, a.ex_interp, a.seed,
                       a.enemy_skin, a.temp, a.device, a.steps)

    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(res, indent=2) + "\n")
        tmp.replace(p)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
