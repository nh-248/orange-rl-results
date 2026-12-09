"""V7w [full knowledge], 6-R88: the R111 selection-tree winners (R116 basket s0@3000 + s1@4000; R117 fruit to
fruit s0@1000 + s1@3000) on the VALIDATION trees 9000-9029, beside the end model and save-best.
Pre-set reading (ROBUSTNESS_PLAN V7w): headline = each winner's validation fruit/h; the learned sequencer's
result = the mean of the two seeds' winners - nearest-first (and - the best rule: basket lam1.0, fruit to
fruit tsp), with the gain criterion of R112 / R113 (learned - nearest >= +4 with the interval above 0).
Paired percentile bootstrap over the 30 trees, 20,000 resamples, tau 30 s (ratio of sums).
Usage: v7w.py basket|direct"""
import json, sys, numpy as np
R = '/home/eue/agri_ws/experiment_results/env6-R88/'
cyc = sys.argv[1]
if cyc == 'basket':
    D = R + 'eval_v6/eval_curves_v6'; W = {0: 's0@3000', 1: 's1@4000'}; best = 'lam1.0'
    rules = ['nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'random']
else:
    D = R + 'eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft'; W = {0: 's0@1000', 1: 's1@3000'}; best = 'tsp'
    rules = ['nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'random', 'tsp']
C = {sd: json.load(open(f'{D}_v7w_seed{sd}.json'))['curves'] for sd in (0, 1)}
C0 = json.load(open(f'{D}_seed0.json'))['curves']          # earlier V7 seed 0 (s0@2500)
C1 = json.load(open(f'{D}_pre_v7w.json'))['curves']           # V7 seed 1 (before V7w)
B = 20000; rng = np.random.default_rng(0); idx = rng.integers(0, 30, (B, 30))
def arr(Cx, a):
    cv = sorted(Cx[a], key=lambda e: e['seed'])
    return (np.array([e['seed'] for e in cv]), np.array([e['outcomes']['picked'] for e in cv], float),
            np.array([e['ep_time'] for e in cv], float))
fph = lambda p, t: p.sum() * 3600 / (t.sum() + 30 * len(t))
ref = arr(C[0], 'nearest')
assert (ref[0] == np.arange(9000, 9030)).all()
for sd in (0, 1):
    for r in rules:                    # the rules' records are the same everywhere (reused)
        a = arr(C[sd], r); assert (a[0] == ref[0]).all()
        b = arr(C0, r); assert (a[1] == b[1]).all() and np.allclose(a[2], b[2]), (sd, r)
for sd, key in W.items():
    assert key in C[sd] and len(C[sd][key]) == 30, (sd, key)
    for k in (f'learned{sd}', f'final{sd}'):    # the reused models' records match the earlier V7 files
        a = arr(C[sd], k); b = arr(C0 if sd == 0 else C1, k); assert (a[1] == b[1]).all() and np.allclose(a[2], b[2]), (sd, k)
def ci(fa):
    v = np.array([fa(i) for i in idx]); return np.percentile(v, [2.5, 97.5])
def show(lbl, pa, ta):
    pn, tn = ref[1], ref[2]
    _, pb, tb = arr(C[0], best)
    m1 = fph(pa, ta) - fph(pn, tn); lo1, hi1 = ci(lambda i: fph(pa[i], ta[i]) - fph(pn[i], tn[i]))
    m2 = fph(pa, ta) - fph(pb, tb); lo2, hi2 = ci(lambda i: fph(pa[i], ta[i]) - fph(pb[i], tb[i]))
    print(f'{lbl:26s} {fph(pa, ta):6.1f}  - nearest {m1:+6.1f} ({lo1:+6.1f} to {hi1:+6.1f})  - {best} {m2:+6.1f} ({lo2:+6.1f} to {hi2:+6.1f})')
print(f'== V7w {cyc} [full knowledge], validation trees 9000-9029, tau 30 s')
print(f'nearest {fph(*ref[1:]):.1f}; {best} {fph(*arr(C[0], best)[1:]):.1f}')
for sd in (0, 1):
    print(f'-- seed {sd}')
    for k, lbl in ((W[sd], f'R111 winner {W[sd]}'), (f'final{sd}', 'end model'), (f'learned{sd}', 'save-best')):
        _, p, t = arr(C[sd], k); show(lbl, p, t)
    left = sum(1 for e in C[sd][W[sd]] if e.get('left'))
    print(f'   winner left {left}/30 trees early')
def mean_of(keys):
    P = [arr(C[sd], k) for sd, k in keys]
    pn, tn = ref[1], ref[2]; _, pb, tb = arr(C[0], best)
    m = np.mean([fph(p, t) for _, p, t in P])
    v1 = np.array([np.mean([fph(p[i], t[i]) for _, p, t in P]) - fph(pn[i], tn[i]) for i in idx])
    v2 = np.array([np.mean([fph(p[i], t[i]) for _, p, t in P]) - fph(pb[i], tb[i]) for i in idx])
    return m, m - fph(pn, tn), np.percentile(v1, [2.5, 97.5]), m - fph(pb, tb), np.percentile(v2, [2.5, 97.5])
for lbl, keys in (('HEADLINE: mean of the R111 winners', [(0, W[0]), (1, W[1])]),
                  ('mean of the end models', [(0, 'final0'), (1, 'final1')]),
                  ('mean of save-best', [(0, 'learned0'), (1, 'learned1')])):
    m, d1, c1, d2, c2 = mean_of(keys)
    gain = d1 >= 4 and c1[0] > 0
    print(f'{lbl:36s} {m:6.1f}  - nearest {d1:+6.1f} ({c1[0]:+6.1f} to {c1[1]:+6.1f})  - {best} {d2:+6.1f} '
          f'({c2[0]:+6.1f} to {c2[1]:+6.1f})  gain criterion: {"GAIN" if gain else "NO GAIN"}')
