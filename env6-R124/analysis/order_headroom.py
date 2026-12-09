"""Offline, written by agri-ws-e1 on 2026-12-04 (user: "lets do this"): the ORDER HEADROOM proxy before the R132
full-knowledge sequencer retrain. How much could the BEST possible picking order save over nearest-first in TRAVEL
time, the part of a tree's time that the order changes? Data: the 6-R124 option logs (per decision: start joint
state, target position, approach planning + trajectory seconds, outcome).

Method:
  1. Approach time model, fitted on picked decisions: approach_s = a + b * dist, dist = metres from the point the
     gripper aims at when the approach starts (tool0 + 0.1965 m along tool z: where the fruit centre sits at a grasp)
     to the target fruit's centre. Only b * dist depends on the order.
  2. Per tree, over the fruit nearest-first PICKED: travel of the executed order vs the best order (exact search,
     Held-Karp), starting at the first decision's start point; fruit to fruit also returns to park at the end (the
     end stow). Basket: every approach starts at the basket, so the travel does not depend on the order (shown).
  3. Saving S = b * (travel_nearest - travel_best), summed over trees, as fruit/h on the run's own totals
     (fruit/h = picks * 3600 / sum(tree time + 30 s)); 95% bootstrap over trees (20,000, seed 0), refitting b each time.
  4. Upper bound with NO model: all distance-dependent approach time removed (b * every approach's distance).
  5. Detectable difference: the noise between two nearest-first runs of the same condition on the same trees, where
     the option logs hold two (basket full knowledge: fk_b_s0 vs confirm_end_b_s0); smallest difference found 80% of
     the time (2.80 x SE). Otherwise the R138 camera run-to-run floor is quoted as the reference.
NOT covered (stated): order effects through reachability (a fruit unlocked or blocked by an earlier pick), plan
difficulty in clutter, failures, LEAVE timing and, under the camera, what each pick reveals. A ceiling on TRAVEL
only, so a small value says the retrain can gain little through travel, not that order cannot matter at all.
Usage: order_headroom.py   (prints; output kept in order_headroom.txt)"""
import glob
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
from orange_rl import vision_model as vm

ROOT = '/home/eue/agri_ws/experiment_results/env6-R124/option_logs/v6/'
GR = 0.144 + 0.0325 + 0.02            # tool0 -> fruit centre at a grasp (GRIPPER_LEN + radius + GRASP_INSET)
PARK = np.array([0.0369, -1.6532, 1.7463, -1.6639, -1.5708, -1.5339])
o, R = vm.ur5e_tool0(PARK)
PARK_PT = o + R[:, 2] * GR
B = 20000


def episodes(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, d, 'ep_*.npz'))):
        z = np.load(f, allow_pickle=True)
        out[int(z['seed'][0])] = {k: z[k] for k in z.files}          # the last file of a seed wins
    return out


def start_pt(z, r):
    oo, RR = vm.ur5e_tool0(np.asarray(z['ll_obs'][r][3:9], float))
    return oo + RR[:, 2] * GR


def tree_rows(z):
    """Per tree: approach rows (dist, seconds) of picked decisions, and the picked fruit in order + the start point."""
    rows, picked = [], []
    for r in range(len(z['k'])):
        a = float(z['ll_plan_s'][r]) + float(z['ll_traj_s'][r])
        if z['outcome'][r] == 'picked' and np.isfinite(a):
            rows.append((np.linalg.norm(z['pos_true'][r] - start_pt(z, r)), a))
            picked.append(np.asarray(z['pos_true'][r], float))
    s0 = start_pt(z, 0) if len(z['k']) else PARK_PT
    return rows, picked, s0


def path_len(pts, s0, end):
    p = [s0] + list(pts) + ([end] if end is not None else [])
    return float(sum(np.linalg.norm(a - b) for a, b in zip(p[:-1], p[1:])))


def best_len(pts, s0, end):
    n = len(pts)
    if n <= 1:
        return path_len(pts, s0, end)
    if n <= 8:
        return min(path_len([pts[i] for i in perm], s0, end) for perm in itertools.permutations(range(n)))
    D = np.array([[np.linalg.norm(a - b) for b in pts] for a in pts])
    ds = [np.linalg.norm(s0 - p) for p in pts]
    de = [np.linalg.norm(p - end) if end is not None else 0.0 for p in pts]
    best = {(1 << i, i): ds[i] for i in range(n)}
    for size in range(2, n + 1):
        for sub in itertools.combinations(range(n), size):
            m = sum(1 << i for i in sub)
            for j in sub:
                best[(m, j)] = min(best[(m ^ (1 << j), i)] + D[i, j] for i in sub if i != j)
    full = (1 << n) - 1
    return min(best[(full, j)] + de[j] for j in range(n))


def analyse(name, d_main, d_noise, direct):
    E = episodes(d_main)
    seeds = sorted(E)
    per = {}
    for s in seeds:
        rows, picked, s0 = tree_rows(E[s])
        end = PARK_PT if direct else None
        if direct:
            near, bestl = path_len(picked, s0, end), best_len(picked, s0, end)
        else:                                       # every approach from the basket: order-free by construction
            near = bestl = 0.0
        per[s] = dict(rows=rows, near=near, best=bestl, picks=float(np.sum(E[s]['picked'])),
                      T=float(np.sum(E[s]['dt'])) + 30.0, dsum=sum(x for x, _ in rows))
    n = len(seeds)

    def fit(idx):
        X = np.array([x for i in idx for x, _ in per[seeds[i]]['rows']]); Y = np.array([y for i in idx for _, y in per[seeds[i]]['rows']])
        A = np.c_[np.ones_like(X), X]
        c, *_ = np.linalg.lstsq(A, Y, rcond=None)
        return c, (1 - (Y - A @ c).var() / Y.var()) if len(Y) > 2 else np.nan

    def gain(idx):
        c, _ = fit(idx)
        P = sum(per[seeds[i]]['picks'] for i in idx); T = sum(per[seeds[i]]['T'] for i in idx)
        S = c[1] * sum(per[seeds[i]]['near'] - per[seeds[i]]['best'] for i in idx)
        U = c[1] * sum(per[seeds[i]]['dsum'] for i in idx)
        return 3600 * P / (T - S) - 3600 * P / T, 3600 * P / (T - U) - 3600 * P / T, S / len(idx)

    all_idx = np.arange(n)
    (a, b), r2 = fit(all_idx)
    g, u, s_tree = gain(all_idx)
    rng = np.random.default_rng(0)
    BS = np.array([gain(rng.integers(0, n, n)) for _ in range(B)])
    P = sum(v['picks'] for v in per.values()); T = sum(v['T'] for v in per.values())
    print(f'== {name}: {n} trees, {int(P)} picks, nearest-first {3600 * P / T:.1f} fruit/h ({d_main})')
    print(f'   approach time model: {a:.2f} s + {b:.2f} s/m x distance (R^2 {r2:.2f}); distance-dependent share of '
          f'tree time {b * sum(v["dsum"] for v in per.values()) / T:.1%}')
    if direct:
        near = sum(v['near'] for v in per.values()); best = sum(v['best'] for v in per.values())
        print(f'   travel over the picked fruit (start -> fruit ... -> park): nearest-first {near:.2f} m, best order '
              f'{best:.2f} m ({100 * (near - best) / max(near, 1e-9):.1f}% shorter)')
    else:
        print('   basket: every approach starts at the basket, so the travel does not depend on the order (0 by construction)')
    print(f'   BEST ORDER saves {s_tree:.2f} s per tree -> +{g:.2f} fruit/h (95% {np.percentile(BS[:, 0], 2.5):+.2f} to '
          f'{np.percentile(BS[:, 0], 97.5):+.2f})')
    print(f'   no-model upper bound (all distance-dependent approach time removed): +{u:.2f} fruit/h (95% up to '
          f'{np.percentile(BS[:, 1], 97.5):+.2f})')
    if d_noise is None:
        print('   noise floor: no second nearest-first run of this condition in the option logs; reference: R138 '
              '([direct] [camera] 6-R124, two nearest-first runs, 60 trees) -1.9 (-10.8 to +7.3), SE ~4.6 -> smallest '
              'difference found 80% of the time ~13 fruit/h at 60 trees, ~18 at 30, ~10.6 at 90')
    if d_noise:
        E2 = episodes(d_noise)
        common = [s for s in seeds if s in E2]
        f1 = lambda idx: 3600 * sum(E[common[i]]['picked'].sum() for i in idx) / sum(E[common[i]]['dt'].sum() + 30 for i in idx)
        f2 = lambda idx: 3600 * sum(E2[common[i]]['picked'].sum() for i in idx) / sum(E2[common[i]]['dt'].sum() + 30 for i in idx)
        m = len(common)
        D = np.array([f1(ix) - f2(ix) for ix in rng.integers(0, m, (B, m))])
        se = D.std()
        print(f'   noise floor: two nearest-first runs on the same {m} trees differ by {f1(np.arange(m)) - f2(np.arange(m)):+.1f} '
              f'(SE {se:.1f}); smallest difference found 80% of the time: {2.80 * se:.1f} fruit/h at {m} trees, '
              f'{2.80 * se * np.sqrt(m / 90):.1f} at 90')
    return g


print('[full knowledge] and [camera], revision 6-R124, nearest-first runs; ORDER HEADROOM IN TRAVEL ONLY (see the docstring)\n')
analyse('[direct] [full knowledge]', 'direct/fk_d_s0/nearest', None, True)
analyse('[basket] [full knowledge]', 'basket/fk_b_s0/nearest', 'basket/confirm_end_b_s0/nearest', False)
analyse('[direct] [camera]', 'direct_perception_touch/cam_rep_d/nearest', None, True)
analyse('[basket] [camera]', 'basket_perception_touch/cam_rep_b/nearest', None, False)
