"""Offline. [basket] [full knowledge], seed 0 of hier_v9if, validation trees 9000-9029. Shift of each learned model's
lead over nearest-first between 6-R88 and 6-R124 (same 30 trees, same weights; --policies-from 6-R88):
shift = (model - nearest)_R124 - (model - nearest)_R88, fruit/h at tau 30 s, paired percentile bootstrap over trees
(20,000), which carries the per-tree run-to-run noise of all FOUR runs. Also with the 6-R88 nearest REPLICATE as the
old baseline, and nearest-first's own change between revisions. Bonferroni: 98.3% intervals for the 3 shifts."""
import json, numpy as np
R = '/home/eue/agri_ws/experiment_results/'
rng = np.random.default_rng(0)
old = json.load(open(R + 'env6-R88/eval_v6/eval_baselines_partial_v6.json'))['arms']
rep = json.load(open(R + 'env6-R88/eval_v6_armsnearest/eval_baselines_partial_v6_armsnearest.json'))['arms']
new = json.load(open(R + 'env6-R124/eval_v6/eval_baselines_partial_v6.json'))['arms']
def get(d, k):
    c = sorted(d[k]['curves'], key=lambda r: r['seed'])
    return np.array([len(r['all_times']) for r in c], float), np.array([r['ep_time'] + 30 for r in c])
fh = lambda p, t, i: 3600 * (p.sum() / t.sum() if i is None else p[i].sum() / t[i].sum())
pNo, tNo = get(old, 'nearest'); pNr, tNr = get(rep, 'nearest'); pNn, tNn = get(new, 'nearest')
B = [rng.integers(0, 30, 30) for _ in range(20000)]
def ci(f, a=0.05):
    bs = np.array([f(i) for i in B]); return f(None), *np.percentile(bs, [100 * a / 2, 100 * (1 - a / 2)])
print(f'nearest fruit/h: 6-R88 {fh(pNo,tNo,None):.1f}, 6-R88 replicate {fh(pNr,tNr,None):.1f}, 6-R124 {fh(pNn,tNn,None):.1f}; '
      'R124 - R88: %+.1f (%+.1f to %+.1f)' % ci(lambda i: fh(pNn, tNn, i) - fh(pNo, tNo, i)))
for name, k in [('save-best', 'model:hier_v9if_seed0.zip:1795196432'), ('end', 'model:hier_v9if_final_seed0.zip:1795200181'),
                ('R111 winner s0@3000', 'model:hier_v9if_snap_seed0_step3000.zip:1795168682')]:
    po, to = get(old, k); pn, tn = get(new, k)
    lo = ci(lambda i: fh(po, to, i) - fh(pNo, tNo, i)); ln = ci(lambda i: fh(pn, tn, i) - fh(pNn, tNn, i))
    s = ci(lambda i: (fh(pn, tn, i) - fh(pNn, tNn, i)) - (fh(po, to, i) - fh(pNo, tNo, i)))
    s2 = ci(lambda i: (fh(pn, tn, i) - fh(pNn, tNn, i)) - (fh(po, to, i) - fh(pNr, tNr, i)))
    print(f'{name:20s} lead R88 {lo[0]:+.1f} ({lo[1]:+.1f} to {lo[2]:+.1f}) | lead R124 {ln[0]:+.1f} ({ln[1]:+.1f} to {ln[2]:+.1f}) | '
          f'shift {s[0]:+.1f} ({s[1]:+.1f} to {s[2]:+.1f}) | with the R88 replicate as baseline {s2[0]:+.1f} ({s2[1]:+.1f} to {s2[2]:+.1f})')
    sb = ci(lambda i: (fh(pn, tn, i) - fh(pNn, tNn, i)) - (fh(po, to, i) - fh(pNo, tNo, i)), a=0.05 / 3)
    print(f'{"":20s} Bonferroni (3 shifts tested, 98.3% interval): shift {sb[0]:+.1f} ({sb[1]:+.1f} to {sb[2]:+.1f}) -> '
          f'{"excludes 0" if sb[1] > 0 or sb[2] < 0 else "includes 0"}')
