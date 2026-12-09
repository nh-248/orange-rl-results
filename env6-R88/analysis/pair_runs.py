"""Paired comparison of two rules evaluations (6-R88), rule by rule and best vs best, until done, tau 30 s.
Usage: pair_runs.py A_folder B_folder [label]   (folders under env6-R88/, A - B is reported)
fruit/h = picks x 3600 / (tree time + 30 s), ratio of sums; 95% percentile bootstrap over trees,
20,000 resamples, paired by tree (seed); layouts checked identical (n_reach per tree)."""
import json, sys, numpy as np
from collections import Counter
R = '/home/eue/agri_ws/experiment_results/env6-R88/'
TAU = 30; B = 20000; rng = np.random.default_rng(0)
A, Bf = sys.argv[1], sys.argv[2]


def load(f):
    d = json.load(open(f"{R}{f}/eval_curves_{f[5:]}.json")); return d['meta'], d['curves']


def arr(cv):
    cv = sorted(cv, key=lambda e: e['seed'])
    return (np.array([e['seed'] for e in cv]), np.array([e['outcomes']['picked'] for e in cv], float),
            np.array([e['ep_time'] for e in cv], float), np.array([e['n_reach'] for e in cv]), cv)


fph = lambda p, t: p.sum() * 3600 / (t.sum() + TAU * len(t))
idx = rng.integers(0, 30, (B, 30))
ma, ca = load(A); mb, cb = load(Bf)
print(f"A = {A}  {ma}\nB = {Bf}  {mb}")
S = {}
print("rule        A       B     A - B (95% CI)          P(>0)  picks A/B  time/tree A/B   s/pick A/B")
for arm in ca:
    if arm not in cb: continue
    sa, pa, ta, na, ea = arr(ca[arm]); sb, pb, tb, nb, eb = arr(cb[arm])
    assert (sa == sb).all(), 'seeds differ'
    same = (na == nb).all()
    S[arm] = (pa, ta, pb, tb, ea, eb)
    v = np.array([fph(pa[i], ta[i]) - fph(pb[i], tb[i]) for i in idx]); lo, hi = np.percentile(v, [2.5, 97.5])
    print(f"{arm:9s} {fph(pa, ta):6.1f}  {fph(pb, tb):6.1f}  {fph(pa, ta) - fph(pb, tb):+6.1f} ({lo:+6.1f} to {hi:+6.1f})  {(v > 0).mean():.3f}"
          f"  {pa.sum():.0f}/{pb.sum():.0f}  {ta.mean():5.1f}/{tb.mean():5.1f}  {ta.sum() / pa.sum():.2f}/{tb.sum() / pb.sum():.2f}"
          + ('' if same else '  [n_reach differs]'))
ba = max(S, key=lambda a: fph(S[a][0], S[a][1])); bb = max(S, key=lambda a: fph(S[a][2], S[a][3]))
v = np.array([fph(S[ba][0][i], S[ba][1][i]) - fph(S[bb][2][i], S[bb][3][i]) for i in idx]); lo, hi = np.percentile(v, [2.5, 97.5])
print(f"best A {ba} {fph(S[ba][0], S[ba][1]):.1f}; best B {bb} {fph(S[bb][2], S[bb][3]):.1f}; best - best "
      f"{fph(S[ba][0], S[ba][1]) - fph(S[bb][2], S[bb][3]):+.1f} ({lo:+.1f} to {hi:+.1f})")
if 'nearest' in S and 'quickest' in S:
    for k, (o, lab) in enumerate(((0, 'A'), (2, 'B'))):
        pq, tq, pn, tn = S['quickest'][o], S['quickest'][o + 1], S['nearest'][o], S['nearest'][o + 1]
        v = np.array([fph(pq[i], tq[i]) - fph(pn[i], tn[i]) for i in idx]); lo, hi = np.percentile(v, [2.5, 97.5])
        print(f"quickest - nearest in {lab}: {fph(pq, tq) - fph(pn, tn):+.1f} ({lo:+.1f} to {hi:+.1f})")
print("ranking A:", [a for _, a in sorted(((fph(S[a][0], S[a][1]), a) for a in S), reverse=True)])
print("ranking B:", [a for _, a in sorted(((fph(S[a][2], S[a][3]), a) for a in S), reverse=True)])
keys = ['escape_failed', 'escape_ok', 'end_stow_failed', 'exec_start_rejected', 'exec_start_retry_gave_up',
        'release_high_drop', 'release_in_place', 'release_on_net', 'release_on_apron', 'release_carry_down',
        'release_carry_down_failed', 'census_deadlock_fruit', 'deposit_failed', 'retreat_failed']
ha = Counter(); hb = Counter()
for arm in S:
    for e in S[arm][4]: ha.update({k: v for k, v in e['health'].items() if isinstance(v, (int, float)) and k != 'wall_s'})
    for e in S[arm][5]: hb.update({k: v for k, v in e['health'].items() if isinstance(v, (int, float)) and k != 'wall_s'})
print("health A (B): " + "  ".join(f"{k}={ha.get(k, 0)}({hb.get(k, 0)})" for k in keys if ha.get(k, 0) or hb.get(k, 0)))
