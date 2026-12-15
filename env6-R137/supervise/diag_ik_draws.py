#!/usr/bin/env python3
"""diag_ik_draws.py -- IK randomness diagnostic (user 2026-12-11: "Run it"; agri-ws-17). Not part of the package.

Question: smoke2 showed the executed pose matches a decision-time replay in only ~65% of attempts. Is that IK noise
(two replays at the same state disagree as often) or a bug (the replay is not faithful)? And how much do the forecasts
move between draws? Measured for BOTH pose levels: shortest (the current one) and the C1 selector (the user's question:
switch back to the learned network?).

Two passes per cycle on --trees N validation trees, nearest-first order, the C1 END selector loaded:
  pass S: shortest executes;  pass L: the C1 selector executes (argmax Q on the live mask).
At every fruit decision, BEFORE the step, two independent execution replays of the chosen fruit (target, fresh IK sweep,
live masks, selector observation) give per draw: shortest's pose, the selector's argmax pose, Q at shortest's pose / 10
(a'), max Q / 10 (a). Then the step executes; the first executed pose is recorded.
Reliability (agri-ws-54's pre-set K rule): var_between / (var_between + var_within) over ALL shown fruit at each
decision (each replayed twice); K = 1 if >= 0.9, else K = 3.
Summary per pass: match_exec (draw 1 = executed) vs R_self (draw 1 = draw 2) for the executing policy's pose, with a tree
bootstrap of their difference; mean |draw1 - draw2| of (a') and (a); the share of decisions where the two draws' (a')
differ by > 0.1 fruit.
Usage: diag_ik_draws.py --perception [--direct] --low-level <C1 END> --trees 3"""
import json
import os
import sys

import numpy as np
import torch

sys.argv += ['--forecast', 'best', '--pose-rule', 'shortest', '--arms', 'nearest']
from orange_rl import run_order_contact_eval as ROE        # noqa: E402
EV = ROE.install()
import orange_rl.run_hier_experiments as RH                 # noqa: E402


def replay(u, i, chooser):
    """One execution replay for fruit i: (shortest pose, argmax pose, Q row) at a fresh IK draw; state restored."""
    o = u.oranges[i]
    saved = (u.target_idx, u.orange_position, getattr(u, '_cached_ik_mask', None), getattr(u, '_mask_config', None))
    mem = {k: (set(o[k]) if k == 'failed_poses' and o.get(k) is not None else o.get(k))
           for k in ('failed_poses', 'failed_cfg') if k in o}
    try:
        u.target_idx, u.orange_position = i, np.asarray(o['pos'], dtype=np.float32)
        if u.use_ik_mask:
            u._cached_ik_mask = u._compute_ik_feasibility_mask()
        obs = np.asarray(u._ll_obs_now(), dtype=np.float32)
        m = np.asarray(u._pose_masks(), dtype=bool)
        a_s = int(chooser(obs, m))
        with torch.no_grad():
            q = u._ll_model.q_net(torch.as_tensor(obs[None], dtype=torch.float32,
                                                  device=u._ll_model.device)).cpu().numpy()[0]
        qm = np.where(m, q, -np.inf)
        a_l = int(np.argmax(qm))
    finally:
        (u.target_idx, u.orange_position, u._cached_ik_mask, u._mask_config) = saved
        for k in ('failed_poses', 'failed_cfg'):
            if k in mem:
                o[k] = mem[k]
            else:
                o.pop(k, None)
    return a_s, a_l, float(q[a_s] / 10.0) if m[a_s] else None, float(qm[a_l] / 10.0) if np.isfinite(qm[a_l]) else None


def main():
    import rclpy
    if not rclpy.ok():
        rclpy.init()
    from orange_rl.pose_rules import make_pose_rule
    ll = RH.load_low_level(RH.LOW_LEVEL_CKPT)
    env = RH.make_env(0, ll)
    u = env.unwrapped
    u.FORECAST_LOG = False
    u.TIME_BUDGET = None
    u.CENSUS_CACHE = os.path.join(RH.OUT_DIR, f'census_cache_eval{EV._V}{EV._CENSUS_TAG}.json')
    short_act, _ = make_pose_rule('shortest', env, topology=EV.CONDITION)
    out = dict(meta=dict(EV.META, diag='ik_draws'), passes={})
    for pas in ('S', 'L'):
        u._pose_rule = short_act if pas == 'S' else None
        u._pose_rule_name = 'shortest' if pas == 'S' else None
        recs = []
        for k in range(EV.N_TREES):
            s = RH.EVAL_SEED_BASE + k
            env.reset(seed=s)
            while True:
                mask = np.asarray(u.action_masks(), bool)
                if not mask[:u.N_MAX_FRUIT].any():
                    break
                i = int(RH._nearest_first(env, mask))
                shown = list(u._fc_shown())
                draws = {j: (replay(u, j, short_act), replay(u, j, short_act)) for j in shown}
                d1, d2 = draws[i] if i in draws else (replay(u, i, short_act), replay(u, i, short_act))
                _o, _r, te, tr, info = env.step(i)
                prims = getattr(u, '_option_primitives', None) or []
                recs.append(dict(seed=s, fruit=i, d1=d1, d2=d2, executed=(int(prims[0]['ll_action']) if prims else None),
                                 outcome=info.get('outcome'),
                                 shown={str(j): [list(x) for x in dd] for j, dd in draws.items()}))
                print(f'[{pas}] tree {s} fruit {i}: draws shortest {d1[0]}/{d2[0]} selector {d1[1]}/{d2[1]} '
                      f'executed {recs[-1]["executed"]}; a\' {d1[2]}/{d2[2]} a {d1[3]}/{d2[3]}', flush=True)
                if te or tr:
                    break
        out['passes'][pas] = recs
    path = os.path.join(EV.RUN_DIR, 'diag_ik_draws.json')
    os.makedirs(EV.RUN_DIR, exist_ok=True)
    json.dump(out, open(path, 'w'), default=float)
    print(f'DIAG saved to {path}', flush=True)
    summarise(out)
    env.close()


def summarise(out):
    for pas, recs in out['passes'].items():
        col = 0 if pas == 'S' else 1
        R = [r for r in recs if r['executed'] is not None]
        mex = np.array([r['d1'][col] == r['executed'] for r in R], float)
        rself = np.array([r['d1'][col] == r['d2'][col] for r in R], float)
        trees = sorted({r['seed'] for r in R})
        idx = np.random.default_rng(0).integers(0, len(trees), (5000, len(trees)))
        by = {t: [j for j, r in enumerate(R) if r['seed'] == t] for t in trees}
        diffs = [np.mean(np.concatenate([mex[by[trees[x]]] for x in b])) - np.mean(np.concatenate([rself[by[trees[x]]] for x in b]))
                 for b in idx]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        dq_r = [abs(r['d1'][2] - r['d2'][2]) for r in R if r['d1'][2] is not None and r['d2'][2] is not None]
        dq_b = [abs(r['d1'][3] - r['d2'][3]) for r in R if r['d1'][3] is not None and r['d2'][3] is not None]
        print(f'== pass {pas} ({"shortest" if pas == "S" else "C1 selector"} executes): {len(R)} decisions on {len(trees)} trees')
        print(f'   match_exec {100 * mex.mean():.1f}%  vs  R_self {100 * rself.mean():.1f}%  (difference '
              f'{100 * (mex.mean() - rself.mean()):+.1f} pts, 95% {100 * lo:+.1f} to {100 * hi:+.1f})')
        for name, c in (("a' (Q at shortest's pose)", 2), ('a (max Q, the selector)', 3)):
            wb, ww = [], []
            for r in R:
                v = [(dd[0][c], dd[1][c]) for dd in r.get('shown', {}).values()
                     if dd[0][c] is not None and dd[1][c] is not None]
                if len(v) < 2:
                    continue
                v = np.array(v, float)
                ww.append(np.mean((v[:, 0] - v[:, 1]) ** 2) / 2.0)        # within-fruit (draw) variance
                wb.append(np.var(v.mean(axis=1), ddof=1))                 # between-fruit variance at that decision
            if wb:
                vb, vw = max(np.mean(wb) - np.mean(ww) / 2.0, 0.0), np.mean(ww)   # fruit means carry vw/2 of draw noise
                rel = vb / (vb + vw) if vb + vw > 0 else float('nan')
                r3 = 3 * rel / (1 + 2 * rel) if np.isfinite(rel) else float('nan')
                print(f'   reliability {name}: {rel:.3f} on {len(wb)} decisions (between {vb:.4f}, within {vw:.4f}); '
                      f'K=3 -> {r3:.3f}; PRE-SET K RULE (agri-ws-54): K = {1 if rel >= 0.9 else 3}')
        print(f"   draw-to-draw |a'| mean {np.mean(dq_r) if dq_r else float('nan'):.3f} fruit (> 0.1: "
              f"{100 * np.mean(np.array(dq_r) > 0.1) if dq_r else float('nan'):.0f}%); |a| mean "
              f"{np.mean(dq_b) if dq_b else float('nan'):.3f} fruit (> 0.1: {100 * np.mean(np.array(dq_b) > 0.1) if dq_b else float('nan'):.0f}%)")


if __name__ == '__main__':
    if '--summarise' in sys.argv:
        summarise(json.load(open(sys.argv[sys.argv.index('--summarise') + 1])))
    else:
        main()
