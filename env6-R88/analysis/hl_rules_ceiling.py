"""High-level headroom, offline [full knowledge], 6-R88, validation trees 9000-9029, tau 30 s.

Question: is there evidence that the ORDER could gain anything over nearest-first that a learner could find?
Ceiling = per tree, the best of the non-random rules (chosen after seeing the outcome), minus nearest.
This is biased UPWARD by run-to-run noise (the max of noisy copies beats one copy even when the rules are
identical), so it is compared with a null: K identical rules, each with independent per-tree noise of the
size seen between two nearest-first runs on the same trees. The second nearest run differs in the pose
choice (basket: shortest-move rule, V1h; fruit to fruit: R90 selector, V2), so its noise is an upper bound,
and the rules' results are correlated on a tree, so the null is also too high: read the comparison as
"no evidence of headroom", not as proof that there is none.
"""
import json
import numpy as np

R = '/home/eue/agri_ws/experiment_results/env6-R88/'
TAU = 30
CASES = [
    ('basket', 'eval_v6/eval_curves_v6.json', 'eval_v6_poseshortest/eval_curves_v6_poseshortest.json',
     ['nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone']),
    ('fruit to fruit', 'eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft.json',
     'eval_v6_direct/eval_curves_v6_direct.json',
     ['nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'tsp']),
]


def load(f):
    out = {}
    for a, cv in json.load(open(R + f))['curves'].items():
        cv = sorted(cv, key=lambda e: e['seed'])
        out[a] = (np.array([e['seed'] for e in cv]), np.array([e['outcomes']['picked'] for e in cv], float),
                  np.array([e['ep_time'] for e in cv], float))
    return out


def rate(p, t):
    return p * 3600 / (t + TAU)


def fph(p, t):
    return p.sum() * 3600 / (t.sum() + TAU * len(t))


rng = np.random.default_rng(0)
idx = rng.integers(0, 30, (20000, 30))
for name, f, rep, rules in CASES:
    D = load(f)
    s0 = D['nearest'][0]
    assert all((D[a][0] == s0).all() for a in rules)
    P = np.stack([D[a][1] for a in rules]); T = np.stack([D[a][2] for a in rules])
    best = rate(P, T).argmax(0); j = np.arange(30)
    pb, tb = P[best, j], T[best, j]
    pn, tn = D['nearest'][1], D['nearest'][2]
    v = np.array([fph(pb[i], tb[i]) - fph(pn[i], tn[i]) for i in idx])
    print(f'== {name} [full knowledge]: per-tree best of {len(rules)} rules - nearest = '
          f'{fph(pb, tb) - fph(pn, tn):+.1f} ({np.percentile(v, 2.5):+.1f} to {np.percentile(v, 97.5):+.1f}) fruit/h; '
          f'best single rule - nearest {max(fph(P[k], T[k]) for k in range(len(rules))) - fph(pn, tn):+.1f}')
    for a in ('learned0', 's0@2500', 'final0'):
        if a in D:
            print(f'   {a} - nearest {fph(*D[a][1:]) - fph(pn, tn):+.1f}')
    E = load(rep)
    assert (E['nearest'][0] == s0).all()
    d = rate(*E['nearest'][1:]) - rate(pn, tn)
    sd = d.std(ddof=1) / np.sqrt(2)
    K = len(rules)
    sims = [(lambda z: (z.max(0) - z[0]).mean())(rng.normal(0, sd, (K, 30))) for _ in range(4000)]
    print(f'   two nearest runs on the same trees: per-tree SD of the difference {d.std(ddof=1):.1f} -> '
          f'per-run noise SD ~{sd:.1f} fruit/h per tree')
    print(f'   null (rules identical, noise only): per-tree max of {K} copies - one copy '
          f'{np.mean(sims):+.1f} (95% {np.percentile(sims, 2.5):+.1f} to {np.percentile(sims, 97.5):+.1f}); '
          f'observed, same per-tree-mean form: {(rate(P, T).max(0) - rate(pn, tn)).mean():+.1f}')
