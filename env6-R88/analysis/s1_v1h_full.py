"""6-R88 [full knowledge]: (1) S1 complete = all eight fruit-to-fruit rules without the carry-down (fine-tuned
selector; nearest + quickest from rules_v6d_nocarrydown_llft, the other six from rules_v6d_nocarrydown_llft6)
paired by tree with the V2 re-run (R98); (2) V1h = basket rules with the shortest-joint-move pose rule, paired
with V1 (R89). Stuck-arm tree runs as R96: escape failed >= 3, retries given up >= 3 or deposits failed >= 3.
Pre-set rules: S1 (ROBUSTNESS_PLAN S1 / R96) - does the order of the rules or the cycle conclusion change?
V1h (as R77) - does the pose choice change the system's fruit/h (best vs best, and per rule)?
tau 30 s, 30 validation trees, paired bootstrap 20,000."""
import json, numpy as np
from math import comb
R = '/home/eue/agri_ws/experiment_results/env6-R88/'
TAU = 30; B = 20000; rng = np.random.default_rng(0); idx = rng.integers(0, 30, (B, 30))
fph = lambda p, t: p.sum() * 3600 / (t.sum() + TAU * len(t))


def curves(f):
    return json.load(open(f"{R}{f}/eval_curves_{f[5:]}.json"))['curves']


def arr(cv):
    cv = sorted(cv, key=lambda e: e['seed'])
    return (np.array([e['seed'] for e in cv]), np.array([e['outcomes']['picked'] for e in cv], float),
            np.array([e['ep_time'] for e in cv], float), cv)


def stuck(e):
    h = e['health']
    return h.get('escape_failed', 0) >= 3 or h.get('exec_start_retry_gave_up', 0) >= 3 or h.get('deposit_failed', 0) >= 3


def ci(fa, fb):
    v = np.array([fa(i) - fb(i) for i in idx]); return np.percentile(v, [2.5, 97.5]), (v > 0).mean()


def fisher_one_sided(a, n1, b, n2):
    """P(X >= a) for X = stuck runs in group 1 under the hypergeometric null."""
    K = a + b; N = n1 + n2
    return sum(comb(K, k) * comb(N - K, n1 - k) for k in range(a, min(K, n1) + 1)) / comb(N, n1)


def compare(title, A, Bc, labA, labB):
    print(f"== {title}")
    print(f"rule       {labA:>8s} {labB:>8s}   A - B (95% CI)        P(>0)  stuck A/B   A - B without stuck trees")
    sa_n = sb_n = 0; nA = nB = 0; bestA = bestB = None
    for arm in Bc:
        if arm not in A: continue
        sa, pa, ta, ea = arr(A[arm]); sb, pb, tb, eb = arr(Bc[arm]); assert (sa == sb).all()
        (lo, hi), P = ci(lambda i: fph(pa[i], ta[i]), lambda i: fph(pb[i], tb[i]))
        ka = [stuck(e) for e in ea]; kb = [stuck(e) for e in eb]; sa_n += sum(ka); sb_n += sum(kb); nA += 30; nB += 30
        keep = np.array([not (x or y) for x, y in zip(ka, kb)])
        pk, tk, qk, uk = pa[keep], ta[keep], pb[keep], tb[keep]; n = keep.sum()
        j = rng.integers(0, n, (B, n))
        v = np.array([fph(pk[i], tk[i]) - fph(qk[i], uk[i]) for i in j]); l2, h2 = np.percentile(v, [2.5, 97.5])
        print(f"{arm:9s} {fph(pa, ta):8.1f} {fph(pb, tb):8.1f}   {fph(pa, ta) - fph(pb, tb):+6.1f} ({lo:+6.1f} to {hi:+6.1f})  {P:.3f}"
              f"  {sum(ka)}/{sum(kb)}  {[int(s) for s, k in zip(sa, ka) if k]}/{[int(s) for s, k in zip(sb, kb) if k]}"
              f"   {fph(pk, tk) - fph(qk, uk):+6.1f} ({l2:+.1f} to {h2:+.1f}), n {n}")
        if bestA is None or fph(pa, ta) > bestA[0]: bestA = (fph(pa, ta), arm, pa, ta)
        if bestB is None or fph(pb, tb) > bestB[0]: bestB = (fph(pb, tb), arm, pb, tb)
    (lo, hi), P = ci(lambda i: fph(bestA[2][i], bestA[3][i]), lambda i: fph(bestB[2][i], bestB[3][i]))
    print(f"best A {bestA[1]} {bestA[0]:.1f}; best B {bestB[1]} {bestB[0]:.1f}; best - best {bestA[0] - bestB[0]:+.1f} ({lo:+.1f} to {hi:+.1f})")
    rk = lambda C: [a for _, a in sorted(((fph(arr(C[a])[1], arr(C[a])[2]), a) for a in C if a in A and a in Bc), reverse=True)]
    print("ranking A:", rk(A)); print("ranking B:", rk(Bc))
    print(f"stuck-arm tree runs A {sa_n}/{nA}, B {sb_n}/{nB}; one-sided Fisher p (A more) {fisher_one_sided(sa_n, nA, sb_n, nB):.3f}")
    for lab, C in (('A', A), ('B', Bc)):
        if 'nearest' in C and 'quickest' in C:
            _, pn, tn, _ = arr(C['nearest']); _, pq, tq, _ = arr(C['quickest'])
            (lo, hi), _ = ci(lambda i: fph(pq[i], tq[i]), lambda i: fph(pn[i], tn[i]))
            print(f"quickest - nearest in {lab}: {fph(pq, tq) - fph(pn, tn):+.1f} ({lo:+.1f} to {hi:+.1f})")
    print()
    return bestA, bestB


s1 = dict(curves('eval_v6_direct_llv4d_ft_nocarrydown_armsnearest-quickest'))
s1.update(curves('eval_v6_direct_llv4d_ft_nocarrydown_armseasiest-keystone-lam0.5-lam1.0-random-tsp'))
v2ft = curves('eval_v6_direct_llv4d_ft'); v1 = curves('eval_v6'); v1h = curves('eval_v6_poseshortest')
bS1, bV2 = compare("S1 complete [direct] [full knowledge]: without the carry-down (A) vs with it, V2 re-run (B); fine-tuned selector",
                   s1, v2ft, 'no CD', 'V2 ft')
bV1h, bV1 = compare("V1h [basket] [full knowledge]: shortest-joint-move pose rule (A) vs learned selector, V1 (B)",
                    v1h, v1, 'V1h', 'V1')
# cycle lead (best fruit to fruit - best basket) under each drop rule / pose choice
for (fa, la), (fb, lb) in (((bS1, 'direct no carry-down'), (bV1, 'basket V1')), ((bV2, 'direct V2 re-run'), (bV1, 'basket V1')),
                           ((bV2, 'direct V2 re-run'), (bV1h, 'basket V1h'))):
    (lo, hi), _ = ci(lambda i: fph(fa[2][i], fa[3][i]), lambda i: fph(fb[2][i], fb[3][i]))
    print(f"cycle lead, best {la} ({fa[1]} {fa[0]:.1f}) - best {lb} ({fb[1]} {fb[0]:.1f}): {fa[0] - fb[0]:+.1f} ({lo:+.1f} to {hi:+.1f})")
# start rejections per run (V1h health)
for lab, C in (('V1h', v1h), ('V1', v1)):
    tot = {a: sum(e['health'].get('exec_start_rejected', 0) for e in C[a]) for a in C}
    print(f"start rejections {lab}: {tot}")
