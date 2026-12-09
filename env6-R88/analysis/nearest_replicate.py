"""Nearest-first replicate (DECISIONS 2026-11-23 item 3): the same rule, unchanged, re-run on the same 30 validation
trees, vs the original record. Usage: nearest_replicate.py basket|direct. tau 30 s, ratio of sums, paired bootstrap."""
import json, sys, numpy as np
R = '/home/eue/agri_ws/experiment_results/env6-R88/'
if sys.argv[1] == 'basket':
    A, O = 'eval_v6_armsnearest/eval_curves_v6_armsnearest.json', 'eval_v6/eval_curves_v6_seed0.json'
else:
    A, O = 'eval_v6_direct_llv4d_ft_armsnearest/eval_curves_v6_direct_llv4d_ft_armsnearest.json', 'eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft_seed0.json'
a = json.load(open(R + A)); o = json.load(open(R + O))
print('replicate meta', a['meta']); print('original  meta', o['meta'])
def arr(C):
    cv = sorted(C['nearest'], key=lambda e: e['seed'])
    return np.array([e['seed'] for e in cv]), np.array([e['outcomes']['picked'] for e in cv], float), np.array([e['ep_time'] for e in cv], float), np.array([e['n_reach'] for e in cv])
sa, pa, ta, na = arr(a['curves']); so, po, to, no = arr(o['curves'])
assert (sa == so).all(); print('same layouts (reachable per tree):', bool((na == no).all()))
fph = lambda p, t: p.sum() * 3600 / (t.sum() + 30 * len(t))
rng = np.random.default_rng(0); idx = rng.integers(0, 30, (20000, 30))
v = np.array([fph(pa[i], ta[i]) - fph(po[i], to[i]) for i in idx]); lo, hi = np.percentile(v, [2.5, 97.5])
print(f'replicate {fph(pa,ta):.1f} (picks {pa.sum():.0f}, time/tree {ta.mean():.1f}) vs original {fph(po,to):.1f} (picks {po.sum():.0f}, time/tree {to.mean():.1f})')
print(f'replicate - original {fph(pa,ta)-fph(po,to):+.1f} ({lo:+.1f} to {hi:+.1f})')
r = lambda p, t: p * 3600 / (t + 30)
d = r(pa, ta) - r(po, to)
print(f'per-tree difference SD {d.std(ddof=1):.1f} -> per-run noise SD {d.std(ddof=1)/np.sqrt(2):.1f} fruit/h per tree; identical trees (picks and time) {int(((pa==po)&(abs(ta-to)<1e-6)).sum())}/30; same picks {int((pa==po).sum())}/30')
print(f'SD of the ratio-of-sums fruit/h over 30 trees implied by the replicate pair: {np.std(v):.1f} (difference), {np.std(v)/np.sqrt(2):.1f} (one run)')
