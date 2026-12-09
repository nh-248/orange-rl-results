"""Offline. [basket] [camera] 6-R124, V4 (cam_rules_b), trees 9000-9059, fruit/h at tau 30 s.
Cause of the flagged start-state failures (R134) and their effect on the rule comparison.
(1) Every 'start state in collision' event in the MoveIt log, with the object and robot link that touch.
(2) Each rule - nearest with and without tree 9054 (95% paired bootstrap over trees, 20,000)."""
import collections
import json
import re

import numpy as np

R = '/home/eue/agri_ws/experiment_results/env6-R124/'
LOG = R + 'supervise/cam_rules_b/moveit_1.log'
EV = R + 'eval_v6_perception_touch/eval_baselines_partial_v6_perception_touch.json'

L = open(LOG, errors='replace').read().splitlines()
pairs = []
for i, l in enumerate(L):
    if 'Start state appears to be in collision' in l:
        obj = '?'
        for j in range(i - 1, max(i - 6, 0), -1):
            m = re.search(r"contact between '([^']+)' \(type '[^']+'\) and '([^']+)'", L[j])
            if m:
                obj = f"{re.sub(r'_[0-9]+$', '_N', m.group(1))} vs {m.group(2)}"
                break
        pairs.append(obj)
print(f'(1) start states in collision: {len(pairs)}', collections.Counter(pairs).most_common())

a = json.load(open(EV))['arms']


def get(k):
    c = sorted(a[k]['curves'], key=lambda r: r['seed'])
    assert [r['seed'] for r in c] == list(range(9000, 9060)), k
    return np.array([len(r['all_times']) for r in c], float), np.array([r['ep_time'] + 30.0 for r in c])


fh = lambda P, T: 3600 * P.sum() / T.sum()
keep = np.arange(9000, 9060) != 9054
rng = np.random.default_rng(0)
B = [rng.integers(0, keep.sum(), keep.sum()) for _ in range(20000)]
Pn, Tn = get('nearest')
print('(2) rule: all 60 trees (- nearest) | without 9054 (- nearest, 95% CI)')
for k in a:
    P, T = get(k)
    P2, T2, Pn2, Tn2 = P[keep], T[keep], Pn[keep], Tn[keep]
    d = fh(P2, T2) - fh(Pn2, Tn2)
    lo, hi = np.percentile([fh(P2[i], T2[i]) - fh(Pn2[i], Tn2[i]) for i in B], [2.5, 97.5])
    print(f'  {k:9s} {fh(P, T):6.1f} ({fh(P, T) - fh(Pn, Tn):+5.1f}) | {fh(P2, T2):6.1f} ({d:+5.1f}, {lo:+5.1f} to {hi:+5.1f})'
          f'   9054: {int(P[~keep][0])} picks in {T[~keep][0] - 30:.1f} s')
