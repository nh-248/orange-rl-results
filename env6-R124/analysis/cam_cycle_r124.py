"""Cycle comparison under the camera in 6-R124 (the thesis comparison, [camera]): fruit to fruit (V3, cam_rules_d) - basket
(V4, cam_rules_b), 60 trees 9000-9059, paired by tree; best vs best (best deterministic rule of each cycle, picked on the
same trees) and rule vs same rule. Then the CHANGE of the cycle lead from [full knowledge] (6-R124, fk_b_s0 / fk_d_s0, trees
9000-9029) to [camera] on the same 30 trees. Fruit/h at tau 30 s; 95% paired percentile bootstrap, 20,000.
Sensitivity: random without tree 9006 (its arm stuck after a contact, R135) and without 9054 (layout gap, R134)."""
import json, numpy as np
A = '/home/eue/agri_ws/experiment_results/env6-R124/'
L = lambda f: json.load(open(A + f))['curves']
cb, cd = L('eval_v6_perception_touch/eval_curves_v6_perception_touch.json'), \
         L('eval_v6_perception_touch_direct_llv4d_ft/eval_curves_v6_perception_touch_direct_llv4d_ft.json')
fb, fd = L('eval_v6/eval_curves_v6_seed0.json'), L('eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft_seed0.json')
rng = np.random.default_rng(0)
fph = lambda p, t: p.sum() * 3600 / (t.sum() + 30 * len(t))
def pt(C, a, keep=None):
    c = sorted(C[a], key=lambda e: e['seed'])
    if keep is not None:
        c = [e for e in c if keep(e['seed'])]
    return np.array([e['seed'] for e in c]), np.array([e['outcomes']['picked'] for e in c], float), np.array([e['ep_time'] for e in c], float)
def boot(f, n):
    idx = rng.integers(0, n, (20000, n)); v = np.array([f(i) for i in idx]); return f(np.arange(n)), *np.percentile(v, [2.5, 97.5])
RULES = ('nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'tsp')   # deterministic rules only (no random, no learned arms)
det = lambda C: [a for a in C if a in RULES]
best = lambda C: max(det(C), key=lambda a: fph(*pt(C, a)[1:]))
bb, bd = best(cb), best(cd)
print(f'== [camera] 6-R124, 60 trees: fruit to fruit - basket')
_, p1, t1 = pt(cd, bd); _, p0, t0 = pt(cb, bb)
d, lo, hi = boot(lambda i: fph(p1[i], t1[i]) - fph(p0[i], t0[i]), 60)
print(f'  best vs best: {bd} {fph(p1, t1):.1f} - {bb} {fph(p0, t0):.1f} = {d:+.1f} ({lo:+.1f} to {hi:+.1f}), {d / fph(p0, t0):+.0%}')
for a in cb:
    _, p1, t1 = pt(cd, a); _, p0, t0 = pt(cb, a)
    d, lo, hi = boot(lambda i: fph(p1[i], t1[i]) - fph(p0[i], t0[i]), 60)
    print(f'  {a:9s} {fph(p1, t1):6.1f} - {fph(p0, t0):6.1f} = {d:+6.1f} ({lo:+6.1f} to {hi:+6.1f}), {d / fph(p0, t0):+.0%}')
print('== change of the cycle lead, [camera] - [full knowledge], 6-R124, trees 9000-9029 (paired)')
k = lambda s: s < 9030
fbb, fbd = best(fb), best(fd)
for lab, (ab, ad, gb, gd) in {'best vs best': (bb, bd, fbb, fbd), 'nearest vs nearest': ('nearest', 'nearest', 'nearest', 'nearest')}.items():
    _, a1, a2 = pt(cd, ad, k); _, b1, b2 = pt(cb, ab, k); _, c1, c2 = pt(fd, gd); _, e1, e2 = pt(fb, gb)
    f = lambda i: (fph(a1[i], a2[i]) - fph(b1[i], b2[i])) - (fph(c1[i], c2[i]) - fph(e1[i], e2[i]))
    d, lo, hi = boot(f, 30)
    print(f'  {lab}: camera lead {fph(a1, a2) - fph(b1, b2):+.1f} ({ad} - {ab}); full knowledge lead {fph(c1, c2) - fph(e1, e2):+.1f} '
          f'({gd} - {gb}); change {d:+.1f} ({lo:+.1f} to {hi:+.1f})')
print('== sensitivity: [direct] [camera] random - nearest')
for drop in ([], [9006], [9006, 9054]):
    keep = lambda s, dr=drop: s not in dr
    s, pr, tr = pt(cd, 'random', keep); _, pn, tn = pt(cd, 'nearest', keep)
    d, lo, hi = boot(lambda i: fph(pr[i], tr[i]) - fph(pn[i], tn[i]), len(s))
    print(f'  without {drop}: {d:+.1f} ({lo:+.1f} to {hi:+.1f})')
