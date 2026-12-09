"""6-R88: (1) does the camera change the cycle lead? lead = best fruit-to-fruit - best basket, [camera] (V3 - V4)
vs [full knowledge] (V2 re-run - V1), and per rule; paired by tree (same validation trees 9000-9029).
(2) descriptive (NOT a pre-set test): V1h - V1 and S1 - V2 re-run averaged over the six deterministic rules
(nearest, quickest, easiest, lam0.5, lam1.0, keystone), paired by tree. tau 30 s, bootstrap 20,000."""
import json, numpy as np
R = '/home/eue/agri_ws/experiment_results/env6-R88/'
TAU = 30; B = 20000; rng = np.random.default_rng(0); idx = rng.integers(0, 30, (B, 30))
fph = lambda p, t: p.sum(-1) * 3600 / (t.sum(-1) + TAU * t.shape[-1])
def C(f):
    c = json.load(open(f"{R}{f}/eval_curves_{f[5:]}.json"))['curves']
    out = {}
    for a, cv in c.items():
        cv = sorted(cv, key=lambda e: e['seed'])
        out[a] = (np.array([e['outcomes']['picked'] for e in cv], float), np.array([e['ep_time'] for e in cv], float))
    return out
v1, v2, v3, v4 = C('eval_v6'), C('eval_v6_direct_llv4d_ft'), C('eval_v6_perception_touch_direct_llv4d_ft'), C('eval_v6_perception_touch')
v1h = C('eval_v6_poseshortest')
s1 = C('eval_v6_direct_llv4d_ft_nocarrydown_armsnearest-quickest'); s1.update(C('eval_v6_direct_llv4d_ft_nocarrydown_armseasiest-keystone-lam0.5-lam1.0-random-tsp'))
def boot(f):
    v = np.array([f(i) for i in idx]); return f(np.arange(30)), *np.percentile(v, [2.5, 97.5])
best = lambda D: max((a for a in D if a in v1 or a == 'tsp'), key=lambda a: fph(*D[a]))
print("== cycle lead under the camera vs full knowledge (fruit to fruit - basket)")
for a in ['nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'random']:
    f = lambda i, a=a: (fph(v3[a][0][i], v3[a][1][i]) - fph(v4[a][0][i], v4[a][1][i])) - (fph(v2[a][0][i], v2[a][1][i]) - fph(v1[a][0][i], v1[a][1][i]))
    d, lo, hi = boot(f)
    print(f"  {a:9s} lead camera {fph(*v3[a]) - fph(*v4[a]):+6.1f}  full knowledge {fph(*v2[a]) - fph(*v1[a]):+6.1f}  change {d:+6.1f} ({lo:+.1f} to {hi:+.1f})")
b1, b2, b3, b4 = best(v1), best(v2), best(v3), best(v4)
f = lambda i: (fph(v3[b3][0][i], v3[b3][1][i]) - fph(v4[b4][0][i], v4[b4][1][i])) - (fph(v2[b2][0][i], v2[b2][1][i]) - fph(v1[b1][0][i], v1[b1][1][i]))
d, lo, hi = boot(f)
print(f"  best vs best: camera {b3}-{b4} {fph(*v3[b3]) - fph(*v4[b4]):+.1f}; full knowledge {b2}-{b1} {fph(*v2[b2]) - fph(*v1[b1]):+.1f}; change {d:+.1f} ({lo:+.1f} to {hi:+.1f})")
for lab, X, Y in (('direct', v3, v2), ('basket', v4, v1)):
    bx, by = best(X), best(Y)
    d, lo, hi = boot(lambda i: fph(X[bx][0][i], X[bx][1][i]) - fph(Y[by][0][i], Y[by][1][i]))
    print(f"  camera cost [{lab}] best {bx} {fph(*X[bx]):.1f} - best {by} {fph(*Y[by]):.1f}: {d:+.1f} ({lo:+.1f} to {hi:+.1f})  ({d / fph(*Y[by]):+.0%})")
print("== descriptive pooled effect over the six deterministic rules (NOT a pre-set test)")
six = ['nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone']
for lab, X, Y in (('V1h - V1 [basket]', v1h, v1), ('S1 - V2 re-run [direct]', s1, v2)):
    d, lo, hi = boot(lambda i: np.mean([fph(X[a][0][i], X[a][1][i]) - fph(Y[a][0][i], Y[a][1][i]) for a in six]))
    sp = np.mean([X[a][1].sum() / X[a][0].sum() - Y[a][1].sum() / Y[a][0].sum() for a in six])
    print(f"  {lab:26s} mean of six {d:+.1f} ({lo:+.1f} to {hi:+.1f});  tree time per pick change {sp:+.2f} s")
