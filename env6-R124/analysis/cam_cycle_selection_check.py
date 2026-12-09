"""Offline check of R135's cycle comparison (agri-ws-e1, 2026-12-03). [camera] 6-R124, 60 trees 9000-9059, fruit/h at tau 30 s.
'Best vs best' picks each cycle's best deterministic rule on the SAME trees it is then measured on (basket: 6 rules,
fruit to fruit: 7 incl. tsp). (1) selection-aware bootstrap: the best rule of each cycle is RE-PICKED inside every
resample (20,000), so the interval includes the selection step; (2) the pre-specifiable comparison, nearest vs nearest;
(3) how often each rule wins the pick across resamples."""
import collections, json, numpy as np
A = '/home/eue/agri_ws/experiment_results/env6-R124/'
L = lambda f: json.load(open(A + f))['curves']
cb = L('eval_v6_perception_touch/eval_curves_v6_perception_touch.json')
cd = L('eval_v6_perception_touch_direct_llv4d_ft/eval_curves_v6_perception_touch_direct_llv4d_ft.json')
DET = ('nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'tsp')
def mat(C):
    a = [k for k in C if k in DET]; P, T = [], []
    for k in a:
        c = sorted(C[k], key=lambda e: e['seed']); assert [e['seed'] for e in c] == list(range(9000, 9060)), k
        P.append([e['outcomes']['picked'] for e in c]); T.append([e['ep_time'] + 30 for e in c])
    return a, np.array(P, float), np.array(T, float)
ab, Pb, Tb = mat(cb); ad, Pd, Td = mat(cd)
fh = lambda P, T, i: 3600 * P[:, i].sum(1) / T[:, i].sum(1)
allt = np.arange(60)
gb, gd = fh(Pb, Tb, allt), fh(Pd, Td, allt)
print(f'basket rules {ab}\nfruit-to-fruit rules {ad}')
print(f'point: best fruit to fruit {ad[gd.argmax()]} {gd.max():.1f} - best basket {ab[gb.argmax()]} {gb.max():.1f} = {gd.max() - gb.max():+.1f}')
rng = np.random.default_rng(0); sel, fixed, nn = [], [], []
wb, wd = collections.Counter(), collections.Counter()
ib, id_ = gb.argmax(), gd.argmax(); jb, jd = ab.index('nearest'), ad.index('nearest')
for _ in range(20000):
    i = rng.integers(0, 60, 60); xb, xd = fh(Pb, Tb, i), fh(Pd, Td, i)
    sel.append(xd.max() - xb.max()); fixed.append(xd[id_] - xb[ib]); nn.append(xd[jd] - xb[jb])
    wb[ab[xb.argmax()]] += 1; wd[ad[xd.argmax()]] += 1
q = lambda v: np.percentile(v, [2.5, 97.5])
print('best vs best, rules fixed as picked (R135):  {:+.1f} to {:+.1f}'.format(*q(fixed)))
print('best vs best, re-picked in every resample:   {:+.1f} to {:+.1f}'.format(*q(sel)))
print(f'nearest vs nearest: {gd[jd] - gb[jb]:+.1f} ({q(nn)[0]:+.1f} to {q(nn)[1]:+.1f})')
print('winner share basket:', {k: round(v / 20000, 2) for k, v in wb.most_common()})
print('winner share fruit to fruit:', {k: round(v / 20000, 2) for k, v in wd.most_common()})
# (4) split-half: pick each cycle's best rule on one half of the trees, measure the difference on the other half
# (2,000 random splits); removes the winner's-curse bias from the point estimate itself.
out, rng2 = [], np.random.default_rng(1)
for _ in range(2000):
    p = rng2.permutation(60); h1, h2 = p[:30], p[30:]
    for a_, b_ in ((h1, h2), (h2, h1)):
        kb, kd = fh(Pb, Tb, a_).argmax(), fh(Pd, Td, a_).argmax()
        out.append(fh(Pd, Td, b_)[kd] - fh(Pb, Tb, b_)[kb])
print(f'split-half (pick on one half, measure on the other): mean {np.mean(out):+.1f}  (2.5-97.5% over splits {np.percentile(out, 2.5):+.1f} to {np.percentile(out, 97.5):+.1f})')
