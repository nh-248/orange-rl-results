"""Offline, no simulator. [full knowledge], 6-R88, both cycles (basket, fruit to fruit).
R120 follow-up (user 2026-11-29: "yes, measure it"): what do start-state failures cost the FULL-KNOWLEDGE
results? Pre-set rule (agri-ws-e1, agreed by the user before this was run):
  the full-knowledge results stand (limitation logged, fix camera-only) if BOTH
   (1) the time charged to these failures is < 1% of episode time on every arm, and
   (2) the difference in their cost between arms is within the R114 noise floor (basket +-6.7,
       fruit to fruit +-10.8 fruit/h, the 95% half-widths of the nearest-first replicate);
  otherwise the fix goes into both conditions and the full-knowledge headline arms are re-run.
A start-state failure on a tree = an instant plan failure (plan_fail_instant: MoveIt refused in < 1 s,
mostly 'start state in collision' -> invalid path) or a start retry that gave up
(exec_start_retry_gave_up: execution rejected because the arm was not where the plan began).
(1) is computed as an UPPER bound: each failure charged T_DECISION + 1 s (plan_s < 1 s).
(2) the cost in fruit/h is estimated from pairs of IDENTICAL policies on the same trees (same network
weights evaluated twice; nearest-first and its replicate): within a pair only the simulator's randomness
differs, so the slope of per-tree fruit/h difference on the difference in failures is the causal cost
per failure. Per-arm cost = slope x the arm's failures per tree (fruit/h at tau 30 s)."""
import csv
import glob
import json
import os

import numpy as np

R = '/home/eue/agri_ws/experiment_results/env6-R88/'
TAU, T_DEC = 30.0, 0.5
rng = np.random.default_rng(0)


def rows(d):
    """{(arm, seed): last health row} of one evaluation folder."""
    out = {}
    for r in csv.DictReader(open(os.path.join(R, d, 'health_per_tree.csv'))):
        out[(r['arm'], int(r['seed']))] = r
    return out


def recs(d):
    """{arm key: {seed: record}} from the evaluation's partial file (arm keys as in the health csv)."""
    f = glob.glob(os.path.join(R, d, 'eval_baselines_partial*.json'))[0]
    a = json.load(open(f))['arms']
    return {k: {int(x['seed']): x for x in v['curves']} for k, v in a.items()}


def fails(h):
    c = json.loads(h['counters'])
    return int(c.get('plan_fail_instant', 0)) + int(c.get('exec_start_retry_gave_up', 0))


def fh(recs_):
    p = sum(len(x['all_times']) for x in recs_)
    t = sum(float(x['ep_time']) + TAU for x in recs_)
    return 3600.0 * p / t


RUNS = {'basket': ['eval_v6', 'eval_v6_armsnearest', 'eval_v6_armsnearest-learned_sel'],
        'fruit to fruit': ['eval_v6_direct_llv4d_ft', 'eval_v6_direct_llv4d_ft_armsnearest',
                           'eval_v6_direct_llv4d_ft_armsnearest-learned_sel']}
NOISE = {'basket': 6.7, 'fruit to fruit': 10.8}


def same_weight_pairs(d):
    """Arms of one folder with identical weights: model keys sharing the file stamp after the last ':'."""
    by = {}
    for k in recs(d):
        if k.startswith('model:'):
            by.setdefault(k.rsplit(':', 1)[1], []).append(k)
    return [(d, v[0], d, v[1]) for v in by.values() if len(v) == 2]


for cyc, dirs in RUNS.items():
    print(f'\n==================== [{cyc}] [full knowledge] 6-R88 ====================')
    H = {d: rows(d) for d in dirs}
    C = {d: recs(d) for d in dirs}
    # ---- (1) time upper bound per arm, and failures per tree ----
    print('(1) per arm: trees with >= 1 failure, failures per tree, charged time (upper bound) / episode time')
    per_arm = []
    worst = 0.0
    for d in dirs:
        for arm, byseed in C[d].items():
            seeds = sorted(byseed)
            f = np.array([fails(H[d][(arm, s)]) if (arm, s) in H[d] else 0 for s in seeds], float)
            T = np.array([float(byseed[s]['ep_time']) for s in seeds])
            share = f.sum() * (T_DEC + 1.0) / T.sum()
            worst = max(worst, share)
            per_arm.append((d, arm, f.mean(), fh(byseed.values())))
            print(f'   {d[8:] or "validation"[:0]:38s} {arm[:44]:44s} trees {np.mean(f > 0):4.0%}  '
                  f'per tree {f.mean():.2f}  time {100 * share:.2f}%')
    print(f'   -> largest charged-time share {100 * worst:.2f}% (rule: < 1%)')
    # ---- (2) causal cost per failure from identical-policy pairs ----
    pairs = [(dirs[0], 'nearest', dirs[1], 'nearest')]
    pairs += same_weight_pairs(dirs[2])
    dx, dy = [], []
    for da, a, db, b in pairs:
        for s in sorted(set(C[da][a]) & set(C[db][b])):
            ra, rb = C[da][a][s], C[db][b][s]
            fa = fails(H[da][(a, s)]) if (a, s) in H[da] else 0
            fb = fails(H[db][(b, s)]) if (b, s) in H[db] else 0
            ya = 3600.0 * len(ra['all_times']) / (float(ra['ep_time']) + TAU)
            yb = 3600.0 * len(rb['all_times']) / (float(rb['ep_time']) + TAU)
            dx.append(fa - fb)
            dy.append(ya - yb)
    dx, dy = np.array(dx, float), np.array(dy, float)
    use = dx != 0
    print(f'(2) identical-policy pairs: {len(pairs)} pairs, {len(dx)} tree pairs, {use.sum()} differ in failures')
    for p in pairs:
        print(f'     {p[0][8:]}:{p[1][:40]}  vs  {p[2][8:]}:{p[3][:40]}')

    def slope(x, y):
        return float((x @ y) / (x @ x)) if (x @ x) > 0 else float('nan')   # through the origin (paired)
    b = slope(dx, dy)
    bs = []
    n = len(dx)
    for _ in range(20000):
        i = rng.integers(0, n, n)
        bs.append(slope(dx[i], dy[i]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    print(f'   cost per failure (per-tree fruit/h): {b:+.2f} ({lo:+.2f} to {hi:+.2f})')
    costs = [(d, arm, b * m, (lo * m, hi * m), y) for d, arm, m, y in per_arm]
    cmax = max(c[2] for c in costs)
    cmin = min(c[2] for c in costs)
    print('   per-arm cost = slope x failures per tree (fruit/h):')
    for d, arm, c, (l, h), y in costs:
        print(f'     {d[8:]:38s} {arm[:44]:44s} {c:+6.1f} ({min(l, h):+.1f} to {max(l, h):+.1f})   fruit/h {y:6.1f}')
    spread = cmax - cmin
    print(f'   -> spread of the cost between arms {spread:.1f} fruit/h (rule: within +-{NOISE[cyc]})')
    print(f'   RULE [{cyc}]: (1) {"PASS" if worst < 0.01 else "FAIL"}  (2) {"PASS" if spread <= NOISE[cyc] else "FAIL"}')
