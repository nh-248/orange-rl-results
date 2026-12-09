"""Full-knowledge re-run in 6-R124 vs its 6-R88 record (R121's rule; user 2026-11-29). [full knowledge], validation
trees 9000-9029, tau 30 s, paired percentile bootstrap over trees (20,000). The 6-R88 policies are EVALUATED in 6-R124
(--policies-from 6-R88). Usage: fk_r124.py basket|direct <seed>
Per arm: fruit/h in 6-R124 and 6-R88, their difference; arm - nearest in each revision and the CHANGE of that difference
(the retrain rule: a learned arm whose (arm - nearest) moves by more than the R114 noise floor -> the user decides).
R114 noise floor = the 95% interval of the nearest-first replicate: basket +0.4 (-5.6 to +6.7), fruit to fruit -1.3
(-10.8 to +7.5); 'moves' = the change's point estimate outside that interval's half-width (basket 6.2, direct 9.2).
Health: start-state failures (plan_fail_instant + exec_start_retry_gave_up), the safety net (settle_*), onsets."""
import json, sys, numpy as np
cyc, seed = sys.argv[1], int(sys.argv[2])
A = '/home/eue/agri_ws/experiment_results/'
if cyc == 'basket':
    N = A + 'env6-R124/eval_v6/eval_curves_v6_seed%d.json' % seed
    O = A + 'env6-R88/eval_v6/' + ('eval_curves_v6_seed0.json' if seed == 0 else 'eval_curves_v6_pre_v7w.json')
    OW = A + 'env6-R88/eval_v6/eval_curves_v6_v7w_seed%d.json' % seed
    HALF = 6.2
else:
    N = A + 'env6-R124/eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft_seed%d.json' % seed
    O = A + 'env6-R88/eval_v6_direct_llv4d_ft/' + ('eval_curves_v6_direct_llv4d_ft_seed0.json' if seed == 0
                                                   else 'eval_curves_v6_direct_llv4d_ft_pre_v7w.json')
    OW = A + 'env6-R88/eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft_v7w_seed%d.json' % seed
    HALF = 9.2
Cn = json.load(open(N))['curves']
Co = dict(json.load(open(O))['curves'])
Co.update({k: v for k, v in json.load(open(OW))['curves'].items() if '@' in k})
rng = np.random.default_rng(0); idx = rng.integers(0, 30, (20000, 30))
def arr(C, a):
    cv = sorted(C[a], key=lambda e: e['seed'])
    return (np.array([e['seed'] for e in cv]), np.array([e['outcomes']['picked'] for e in cv], float),
            np.array([e['ep_time'] for e in cv], float))
fph = lambda p, t: p.sum() * 3600 / (t.sum() + 30 * len(t))
def ci(f):
    v = np.array([f(i) for i in idx]); return np.percentile(v, [2.5, 97.5])
_, pn, tn = arr(Cn, 'nearest'); _, po, to = arr(Co, 'nearest')
print(f'== {cyc} seed {seed} [full knowledge]: 6-R124 (re-run) vs 6-R88 (record), validation 9000-9029, tau 30 s')
print(f'{"arm":10s} {"R124":>7s} {"R88":>7s}  R124-R88 (95%)          | arm-nearest R124 | R88   | change (95%)        moves?')
moved = []
for a in Cn:
    if a not in Co:
        continue
    s1, p1, t1 = arr(Cn, a); s0, p0, t0 = arr(Co, a)
    assert (s1 == s0).all()
    d = fph(p1, t1) - fph(p0, t0); lo, hi = ci(lambda i: fph(p1[i], t1[i]) - fph(p0[i], t0[i]))
    dn1 = fph(p1, t1) - fph(pn, tn); dn0 = fph(p0, t0) - fph(po, to)
    ch = dn1 - dn0
    clo, chi = ci(lambda i: (fph(p1[i], t1[i]) - fph(pn[i], tn[i])) - (fph(p0[i], t0[i]) - fph(po[i], to[i])))
    learned = a.startswith(('learned', 'final', 's0@', 's1@'))
    mv = learned and abs(ch) > HALF
    moved += [a] if mv else []
    print(f'{a:10s} {fph(p1, t1):7.1f} {fph(p0, t0):7.1f}  {d:+6.1f} ({lo:+6.1f} to {hi:+6.1f}) | {dn1:+6.1f} | {dn0:+6.1f} | '
          f'{ch:+6.1f} ({clo:+6.1f} to {chi:+6.1f})  {"MOVES" if mv else ("-" if not learned else "no")}')
print(f'retrain rule (learned arms, |change of arm-nearest| > {HALF}): {"TRIGGERED for " + ", ".join(moved) if moved else "not triggered"}')
def h(C, a, k):
    return sum((e.get('health') or {}).get(k, 0) for e in C[a])
print('health per arm (sums over 30 trees): start-state failures R124 / R88 | settle waits, wait s, re-holds, failed | onsets')
for a in Cn:
    ss1 = h(Cn, a, 'plan_fail_instant') + h(Cn, a, 'exec_start_retry_gave_up')
    ss0 = (h(Co, a, 'plan_fail_instant') + h(Co, a, 'exec_start_retry_gave_up')) if a in Co else float('nan')
    print(f'  {a:10s} {ss1:4d} / {ss0:4.0f} | {h(Cn, a, "settle_waits"):4d} {h(Cn, a, "settle_wait_ms") / 1000:7.1f} '
          f'{h(Cn, a, "settle_rehold"):4d} {h(Cn, a, "settle_failed"):3d} | {h(Cn, a, "shake_onsets"):4d}')
