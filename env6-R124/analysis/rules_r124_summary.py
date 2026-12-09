"""Offline. [full knowledge], 6-R124, both cycles, validation trees 9000-9029, fruit/h at tau 30 s (until done).
Each rule's lead over nearest-first IN 6-R124, with 95% paired percentile bootstrap intervals over trees (20,000),
for the 6-R124 rows of THESIS_RESULTS (user 2026-12-01: separate old and new environment results).
Records: the rules of the chain_fk_r124 runs (fk_b_s0 basket, fk_d_s0 fruit to fruit; R125 / R128).
Pose choice lowlevel_v4 (basket) / lowlevel_v4d_ft (fruit to fruit), both trained in 6-R88."""
import json

import numpy as np

R = '/home/eue/agri_ws/experiment_results/env6-R124/'
rng = np.random.default_rng(0)
B = [rng.integers(0, 30, 30) for _ in range(20000)]
RUNS = {'basket': 'eval_v6/eval_baselines_partial_v6.json',
        'fruit to fruit': 'eval_v6_direct_llv4d_ft/eval_baselines_partial_v6_direct_llv4d_ft.json'}


def get(a, k):
    c = sorted(a[k]['curves'], key=lambda r: r['seed'])
    assert [r['seed'] for r in c] == list(range(9000, 9030)), k
    return np.array([len(r['all_times']) for r in c], float), np.array([r['ep_time'] + 30.0 for r in c])


fh = lambda x, i: 3600 * (x[0].sum() / x[1].sum() if i is None else x[0][i].sum() / x[1][i].sum())


def ci(f):
    bs = np.array([f(i) for i in B])
    return f(None), *np.percentile(bs, [2.5, 97.5])


for cyc, f in RUNS.items():
    a = json.load(open(R + f))['arms']
    rules = [k for k in a if not k.startswith('model:')]
    N = get(a, 'nearest')
    print(f'\n[{cyc}] [full knowledge] 6-R124: nearest-first {fh(N, None):.1f} fruit/h')
    for k in rules:
        if k == 'nearest':
            continue
        X = get(a, k)
        d = ci(lambda i: fh(X, i) - fh(N, i))
        sig = 'above 0' if d[1] > 0 else 'below 0' if d[2] < 0 else 'n.s.'
        print(f'  {k:9s} {fh(X, None):6.1f}   - nearest {d[0]:+5.1f} ({d[1]:+5.1f} to {d[2]:+5.1f})  {sig}')
