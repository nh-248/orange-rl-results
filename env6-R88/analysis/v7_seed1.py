"""V7 seed 1 (and seeds 0 + 1) [full knowledge], 6-R88. Usage: v7_seed1.py basket|direct
HEADLINE (R111) = selection-tree winner, pending: until then the END model (final<seed>) is quoted.
Paired percentile bootstrap over the 30 validation trees, 20,000 resamples, tau 30 s (ratio of sums)."""
import json, sys, numpy as np
R = '/home/eue/agri_ws/experiment_results/env6-R88/'
cyc = sys.argv[1]
if cyc == 'basket':
    F1 = R + 'eval_v6/eval_curves_v6.json'; F0 = R + 'eval_v6/eval_curves_v6_seed0.json'
    rules = ['nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'random']; best = 'lam1.0'
else:
    F1 = R + 'eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft.json'; F0 = R + 'eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft_seed0.json'
    rules = ['nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'random', 'tsp']; best = 'tsp'
C1 = json.load(open(F1))['curves']; C0 = json.load(open(F0))['curves']
print(cyc, 'seed-1 arms:', sorted(C1)); 
B = 20000; rng = np.random.default_rng(0); idx = rng.integers(0, 30, (B, 30))
def arr(C, a):
    cv = sorted(C[a], key=lambda e: e['seed'])
    return np.array([e['seed'] for e in cv]), np.array([e['outcomes']['picked'] for e in cv], float), np.array([e['ep_time'] for e in cv], float), np.array([e['n_reach'] for e in cv])
fph = lambda p, t: p.sum() * 3600 / (t.sum() + 30 * len(t))
s, _, _, n = arr(C1, 'nearest'); s0, _, _, n0 = arr(C0, 'nearest'); assert (s == s0).all() and (n == n0).all()
for r in rules:   # rules records must be the same in both files (reused)
    a = arr(C1, r); b = arr(C0, r); assert (a[1] == b[1]).all() and np.allclose(a[2], b[2]), r
L1 = [a for a in C1 if a not in rules and a.endswith('1') or '@' in a and a.startswith('s1')]
print('arm          fruit/h  picks  time/tree  left')
for a in rules + sorted(L1):
    _, p, t, _ = arr(C1, a); print(f'{a:11s} {fph(p,t):7.1f}  {p.sum():4.0f}  {t.mean():6.1f}  {sum(1 for e in C1[a] if e.get("left"))}')
def pair(Ca, a, Cb, b):
    _, pa, ta, _ = arr(Ca, a); _, pb, tb, _ = arr(Cb, b)
    v = np.array([fph(pa[i], ta[i]) - fph(pb[i], tb[i]) for i in idx]); return fph(pa, ta) - fph(pb, tb), *np.percentile(v, [2.5, 97.5])
for a in sorted(L1):
    print(f'--- {a} (seed 1) - each rule')
    for r in rules:
        m, lo, hi = pair(C1, a, C1, r); print(f'   - {r:9s} {m:+6.1f} ({lo:+6.1f} to {hi:+6.1f})')
# mean over seeds 0 + 1 of the END models (final0, final1), and of the save-best (learned0, learned1)
for tag, (a0, a1) in (('END models', ('final0', 'final1')), ('save-best models', ('learned0', 'learned1')), ('mid snapshots', ('s0@2500', 's1@2500'))):
    if a0 not in C0 or a1 not in C1: continue
    _, p0, t0, _ = arr(C0, a0); _, p1, t1, _ = arr(C1, a1)
    for r in ('nearest', best):
        _, pr, tr, _ = arr(C1, r)
        v = np.array([(fph(p0[i], t0[i]) + fph(p1[i], t1[i])) / 2 - fph(pr[i], tr[i]) for i in idx]); lo, hi = np.percentile(v, [2.5, 97.5])
        m = (fph(p0, t0) + fph(p1, t1)) / 2
        print(f'MEAN over seeds 0+1, {tag}: {m:.1f} (seed 0 {fph(p0,t0):.1f}, seed 1 {fph(p1,t1):.1f}); - {r} {m - fph(pr, tr):+.1f} ({lo:+.1f} to {hi:+.1f})')
st = lambda h: h.get('escape_failed', 0) >= 3 or h.get('exec_start_retry_gave_up', 0) >= 3 or h.get('deposit_failed', 0) >= 3
print('stuck-arm trees (seed 1 learned):', {a: sum(st(e['health'] or {}) for e in C1[a]) for a in L1})
