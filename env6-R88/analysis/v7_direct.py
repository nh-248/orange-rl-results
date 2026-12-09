"""V7 [direct] (fruit to fruit) [full knowledge], 6-R88: learned sequencer hier_v9ifd seed 0 (10,000 decisions) (selected = learned0, mid snapshot
s0@2500, end final0) vs every rule, until done, tau 30 s. Paired percentile bootstrap over the 30 validation trees
(9000-9029), 20,000 resamples. fruit/h = sum picks x 3600 / sum (tree time + tau)."""
import json, numpy as np
R = '/home/eue/agri_ws/experiment_results/env6-R88/'
d = json.load(open(R + 'eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft.json')); C = d['curves']; print(d['meta'])
B = 20000; rng = np.random.default_rng(0); idx = rng.integers(0, 30, (B, 30))
def arr(a):
    cv = sorted(C[a], key=lambda e: e['seed'])
    return (np.array([e['seed'] for e in cv]), np.array([e['outcomes']['picked'] for e in cv], float),
            np.array([e['ep_time'] for e in cv], float), np.array([e['n_reach'] for e in cv]))
def fph(p, t, tau=30): return p.sum() * 3600 / (t.sum() + tau * len(t))
rules = ['nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'random', 'tsp']
L = ['learned0', 's0@2500', 'final0']
s0, _, _, n0 = arr('nearest')
for a in C: s, _, _, n = arr(a); assert (s == s0).all() and (n == n0).all(), a
print('arm        fruit/h  picks  time/tree  s/pick')
for a in rules + L:
    _, p, t, _ = arr(a); print(f'{a:9s}  {fph(p,t):6.1f}  {p.sum():4.0f}  {t.mean():6.1f}  {t.sum()/p.sum():5.2f}')
def pair(a, b, tau=30):
    _, pa, ta, _ = arr(a); _, pb, tb, _ = arr(b)
    v = np.array([fph(pa[i], ta[i], tau) - fph(pb[i], tb[i], tau) for i in idx]); lo, hi = np.percentile(v, [2.5, 97.5])
    return fph(pa, ta, tau) - fph(pb, tb, tau), lo, hi, (v > 0).mean()
for l in L:
    print(f'--- {l} - each rule (tau 30 s)')
    for r in rules:
        m, lo, hi, pp = pair(l, r); print(f'  {l} - {r:9s} {m:+6.1f} ({lo:+6.1f} to {hi:+6.1f})  P(>0) {pp:.3f}')
print('--- tau sweep, learned0 - nearest / - tsp')
for tau in (0, 15, 30, 60, 120, 180):
    a = pair('learned0', 'nearest', tau); b = pair('learned0', 'tsp', tau)
    print(f'  tau {tau:3d}: - nearest {a[0]:+5.1f} ({a[1]:+5.1f} to {a[2]:+5.1f}) | - tsp {b[0]:+5.1f} ({b[1]:+5.1f} to {b[2]:+5.1f})')
m, lo, hi, pp = pair('lam1.0', 'nearest'); print(f'lam1.0 - nearest {m:+.1f} ({lo:+.1f} to {hi:+.1f})')
# stuck-arm trees (as R96/R102): escape_failed >= 3 or retries given up >= 3 or deposits failed >= 3
def stuck(a):
    k = 0
    for e in C[a]:
        h = e.get('health') or {}
        if h.get('escape_failed', 0) >= 3 or h.get('exec_start_retry_gave_up', 0) >= 3 or h.get('deposit_failed', 0) >= 3: k += 1
    return k
print('stuck-arm trees:', {a: stuck(a) for a in rules + L})
print('health keys example:', sorted((C['learned0'][0].get('health') or {}).keys())[:30])
_, p, t, _ = arr('learned0'); _, pn, tn, _ = arr('nearest')
fl = lambda p, t: p * 3600 / (t + 30)
dt = fl(p, t) - fl(pn, tn); print('per-tree learned0 - nearest: better/worse/equal', (dt > 1e-9).sum(), (dt < -1e-9).sum(), (abs(dt) <= 1e-9).sum(), ' identical picks+time trees:', int(((p == pn) & (abs(t - tn) < 1e-6)).sum()))
