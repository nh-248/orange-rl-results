"""F-CF decision 1, PAIRED comparisons (agri-ws-54 review 2026-12-13: overlapping intervals are not a test). Offline, no
simulator, descriptive; for ledger R151. Reads the F-CF d1 records (o1_fcf_d1_d: fruit to fruit, the C1 selector
executing, live forecast K = 3, 60 trees 9000-9059, repeats on every 2nd tree).
Per tree (same-state, legal attempts; a candidate's gain = its mean realized gain over its attempts, r = picked - cost -
rho * dt, rho = the selector's meta rho):
  ranking(v)  = concordant / pairs among the tree's candidates whose mean gains differ (forecast ties 1/2)
  regret(v)   = best candidate's gain - the gain of v's top pick (nearest: nearest-first's pick)
Paired percentile bootstrap over trees (20,000, seed 0), ratio of sums for ranking:
  a_live - b_legal ranking; a_live - a_best ranking; regret(nearest) - regret(a_live);
  on the SAME repeated trees: a_live ranking (vs rep-0 gains) - the repeat ceiling (rep-0 vs rep-1 ranking).
Usage: c1_fcf_d1_paired.py"""
import json
import re

import numpy as np

BASE = '/home/eue/agri_ws/experiment_results/env6-R137/'
path = re.findall(r'F-CF saved to (\S+)', open(BASE + 'supervise/o1_fcf_d1_d/job.log', errors='replace').read())[-1]
D = json.load(open(path))
rho_s = float(D['meta']['rho_fruit_per_h']) / 3600.0
COL = dict(a_live=5, a_best=0, b_legal=2)
rng = np.random.default_rng(0)


def conc(f, g, keys):
    c = p = 0.0
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            i, j = keys[a], keys[b]
            if g[i] == g[j] or f.get(i) is None or f.get(j) is None:
                continue
            p += 1
            c += 0.5 if f[i] == f[j] else float((f[i] > f[j]) == (g[i] > g[j]))
    return c, p


T = []
for t in D['trees']:
    att = [a for a in t.get('attempts', []) if a.get('legal') and a.get('same_state')]
    gains = {}
    for a in att:
        gains.setdefault(a['fruit'], {})[a['rep']] = a['picked'] - a['contact_cost'] - rho_s * a['dt']
    fr = sorted(gains)
    if len(fr) < 2:
        continue
    mean = {f: np.mean(list(gains[f].values())) for f in fr}
    fc = {v: {f: (t['rows'][str(f)][c] if str(f) in t['rows'] else None) for f in fr} for v, c in COL.items()}
    best = max(mean.values())
    row = dict(seed=t['seed'])
    for v in COL:
        row[v] = conc(fc[v], mean, fr)
        keys = [f for f in fr if fc[v][f] is not None]
        row['reg_' + v] = best - mean[max(keys, key=lambda f: fc[v][f])] if keys else np.nan
    row['reg_nearest'] = best - mean[t['nearest']] if t.get('nearest') in mean else np.nan
    r0 = {f: g[0] for f, g in gains.items() if 0 in g and 1 in g}
    r1 = {f: g[1] for f, g in gains.items() if 0 in g and 1 in g}
    if len(r0) >= 2:
        k = sorted(r0)
        row['rep_ceiling'] = conc(r0, r1, k)
        row['live_vs_rep0'] = conc(fc['a_live'], r0, [f for f in k if fc['a_live'][f] is not None])
    T.append(row)
n = len(T)
idx = rng.integers(0, n, (20000, n))
ratio = lambda rows, key: sum(r[key][0] for r in rows) / max(sum(r[key][1] for r in rows), 1e-12)


def boot(fn, rows, ix):
    pt = fn(rows)
    v = np.array([fn([rows[j] for j in i]) for i in ix])
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return pt, lo, hi


print(f'== F-CF d1 PAIRED (fruit to fruit, the selector executing, K 3): {n} trees; {path}')
for a, b in (('a_live', 'b_legal'), ('a_live', 'a_best')):
    pt, lo, hi = boot(lambda R: ratio(R, a) - ratio(R, b), T, idx)
    print(f'  ranking {a} - {b}: {100 * pt:+.1f} pts (95% {100 * lo:+.1f} to {100 * hi:+.1f})')
pt, lo, hi = boot(lambda R: np.nanmean([r['reg_nearest'] - r['reg_a_live'] for r in R]), T, idx)
print(f'  regret(nearest) - regret(a_live): {pt:+.3f} fruit per first decision (95% {lo:+.3f} to {hi:+.3f})')
Rr = [r for r in T if 'rep_ceiling' in r]
ir = rng.integers(0, len(Rr), (20000, len(Rr)))
pt, lo, hi = boot(lambda R: ratio(R, 'live_vs_rep0') - ratio(R, 'rep_ceiling'), Rr, ir)
print(f'  on the same {len(Rr)} repeated trees: a_live ranking vs rep-0 {100 * ratio(Rr, "live_vs_rep0"):.1f}% - repeat '
      f'ceiling {100 * ratio(Rr, "rep_ceiling"):.1f}% = {100 * pt:+.1f} pts (95% {100 * lo:+.1f} to {100 * hi:+.1f})')
