"""R108 re-run with the TRUE run-to-run noise (R114 nearest-first replicates), [full knowledge], 6-R88, validation
trees 9000-9029, tau 30 s. Same method as hl_rules_ceiling.py (agri-ws-e1): ceiling = per tree the best of the
non-random rules (chosen after the outcome) minus nearest; null = K identical rules, each with independent per-tree
Gaussian noise; ONLY the noise source changes: SD from the unchanged nearest-first replicate pair (R114)."""
import json
import numpy as np
R = '/home/eue/agri_ws/experiment_results/env6-R88/'
TAU = 30
CASES = [
    ('basket', 'eval_v6/eval_curves_v6_seed0.json', 'eval_v6_armsnearest/eval_curves_v6_armsnearest.json',
     ['nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone']),
    ('fruit to fruit', 'eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft_seed0.json',
     'eval_v6_direct_llv4d_ft_armsnearest/eval_curves_v6_direct_llv4d_ft_armsnearest.json',
     ['nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'tsp']),
]
def load(f):
    out = {}
    for a, cv in json.load(open(R + f))['curves'].items():
        cv = sorted(cv, key=lambda e: e['seed'])
        out[a] = (np.array([e['seed'] for e in cv]), np.array([e['outcomes']['picked'] for e in cv], float),
                  np.array([e['ep_time'] for e in cv], float))
    return out
rate = lambda p, t: p * 3600 / (t + TAU)
fph = lambda p, t: p.sum() * 3600 / (t.sum() + TAU * len(t))
rng = np.random.default_rng(0); idx = rng.integers(0, 30, (20000, 30))
for name, f, rep, rules in CASES:
    D = load(f); s0 = D['nearest'][0]
    assert all((D[a][0] == s0).all() for a in rules)
    P = np.stack([D[a][1] for a in rules]); T = np.stack([D[a][2] for a in rules])
    best = rate(P, T).argmax(0); j = np.arange(30); pb, tb = P[best, j], T[best, j]
    pn, tn = D['nearest'][1], D['nearest'][2]
    v = np.array([fph(pb[i], tb[i]) - fph(pn[i], tn[i]) for i in idx])
    E = load(rep); assert (E['nearest'][0] == s0).all()
    d = rate(*E['nearest'][1:]) - rate(pn, tn); sd = d.std(ddof=1) / np.sqrt(2); K = len(rules)
    sims = np.array([(lambda z: (z.max(0) - z[0]).mean())(rng.normal(0, sd, (K, 30))) for _ in range(4000)])
    obs = (rate(P, T).max(0) - rate(pn, tn)).mean()
    print(f'== {name} [full knowledge]: per-tree best of {K} rules - nearest = {fph(pb, tb) - fph(pn, tn):+.1f} '
          f'({np.percentile(v, 2.5):+.1f} to {np.percentile(v, 97.5):+.1f}); per-tree-mean form {obs:+.1f}')
    print(f'   TRUE noise (nearest replicate, R114): per-tree SD of the difference {d.std(ddof=1):.1f} -> per run {sd:.1f}')
    print(f'   null (K identical rules, noise only): mean {sims.mean():+.1f}, median {np.median(sims):+.1f}, '
          f'95% {np.percentile(sims, 2.5):+.1f} to {np.percentile(sims, 97.5):+.1f}; 95th percentile {np.percentile(sims, 95):+.1f}; '
          f'share of null draws >= observed {np.mean(sims >= obs):.3f}')
