"""Camera rules runs in 6-R124 (V4 basket = cam_rules_b, V3 fruit to fruit = cam_rules_d). [camera], revision 6-R124,
60 validation trees 9000-9059, order rules until done, pose choice by the 6-R88 full-knowledge selectors (EVALUATED via
--policies-from 6-R88), carry-down on (fruit to fruit). Fruit/h = sum picks * 3600 / (sum tree time + 30 s per tree);
95% paired percentile bootstrap over trees, 20,000 resamples. Usage: cam_r124.py basket|direct
 (1) each rule - nearest-first (paired, 60 trees);
 (2) the camera cost: [camera] - [full knowledge] in 6-R124, same rule, on the 30 shared trees 9000-9029 (full-knowledge
     records = the fk_b_s0 / fk_d_s0 runs, R125 / R128); a CONTRAST between knowledge levels, never pooled;
 (3) contacts per arm (PROVISIONAL thresholds, Q21d not run): firm fruit contacts, wood contacts, brushes, the
     reverse-out stops (contact_stop_log), detection;
 (4) health: start-state failures, the settle safety net, failed retreats."""
import json, sys, numpy as np
cyc = sys.argv[1]
A = '/home/eue/agri_ws/experiment_results/env6-R124/'
if cyc == 'basket':
    CAM = A + 'eval_v6_perception_touch/eval_curves_v6_perception_touch.json'
    FK = A + 'eval_v6/eval_curves_v6_seed0.json'
else:
    CAM = A + 'eval_v6_perception_touch_direct_llv4d_ft/eval_curves_v6_perception_touch_direct_llv4d_ft.json'
    FK = A + 'eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft_seed0.json'
D = json.load(open(CAM)); C = D['curves']; meta = D.get('meta', {})
assert meta.get('env_revision') == '6-R124', meta.get('env_revision')
F = json.load(open(FK))['curves']
TAU = 30
rng = np.random.default_rng(0)
def cv(Cx, a):
    return sorted(Cx[a], key=lambda e: e['seed'])
def pt(Cx, a):
    c = cv(Cx, a)
    return (np.array([e['seed'] for e in c]), np.array([e['outcomes']['picked'] for e in c], float),
            np.array([e['ep_time'] for e in c], float))
fph = lambda p, t: p.sum(-1) * 3600 / (t.sum(-1) + TAU * t.shape[-1])
def boot(f, n):
    idx = rng.integers(0, n, (20000, n)); v = np.array([f(i) for i in idx]); return f(np.arange(n)), *np.percentile(v, [2.5, 97.5])
s_n, p_n, t_n = pt(C, 'nearest'); n = len(s_n)
print(f'== [camera] [{cyc}] 6-R124, {n} trees {s_n.min()}-{s_n.max()}, low level {meta.get("low_level")}, policies_from {meta.get("policies_from")}, '
      f'contact rule {meta.get("contact_rule")}')
print('(1) rule - nearest-first, fruit/h at tau 30 s, paired over trees')
print(f'{"rule":9s} {"fruit/h":>7s} {"picks/tree":>10s}  rule - nearest (95%)')
best = None
for a in C:
    s, p, t = pt(C, a); assert (s == s_n).all()
    d, lo, hi = boot(lambda i: fph(p[i], t[i]) - fph(p_n[i], t_n[i]), n)
    tag = '' if a == 'nearest' else f'{d:+6.1f} ({lo:+6.1f} to {hi:+6.1f}){"  *" if lo > 0 or hi < 0 else ""}'
    print(f'{a:9s} {fph(p, t):7.1f} {p.mean():10.2f}  {tag}')
    if a != 'random' and (best is None or fph(p, t) > fph(*pt(C, best)[1:])):
        best = a
print(f'best deterministic rule: {best} {fph(*pt(C, best)[1:]):.1f}')
print('(2) the camera cost in 6-R124: [camera] - [full knowledge], same rule, trees 9000-9029 (fk_*_s0 records)')
for a in C:
    if a not in F:
        continue
    s, p, t = pt(C, a); m = s < 9030
    sf, pf, tf = pt(F, a); assert (sf == s[m]).all()
    pc, tc = p[m], t[m]
    d, lo, hi = boot(lambda i: fph(pc[i], tc[i]) - fph(pf[i], tf[i]), 30)
    print(f'  {a:9s} camera {fph(pc, tc):6.1f}  full knowledge {fph(pf, tf):6.1f}  difference {d:+6.1f} ({lo:+6.1f} to {hi:+6.1f})  '
          f'({d / fph(pf, tf):+.0%}); picks/tree {pc.mean():.2f} vs {pf.mean():.2f}')
def P(e, k):
    return (e.get('percept') or {}).get(k, 0)
def Hh(e, k):
    return (e.get('health') or {}).get(k, 0)
print('(3) contacts per arm, sums over the trees (PROVISIONAL thresholds): firm fruit contacts (outcome), wood contacts, '
      'brushes, brushes per pick, fruit brushed / then picked; reverse-out stops (ok), mean charged s per stop; '
      'detected share of reachable fruit')
for a in C:
    c = cv(C, a)
    picks = sum(e['outcomes']['picked'] for e in c)
    firm = sum(e['outcomes'].get('contact', 0) for e in c)
    wood = sum(P(e, 'wood_contacts') + P(e, 'carry_wood_contacts') for e in c)
    br = sum(P(e, 'brushes') for e in c)
    bf = sum(P(e, 'brushed_fruit') for e in c); bp = sum(P(e, 'brushed_then_picked') for e in c)
    stops = [s for e in c for s in (P(e, 'contact_stop_log') or [])]
    ok = sum(1 for s in stops if s.get('reverse_ok'))
    chg = np.mean([s['charged_s'] for s in stops]) if stops else float('nan')
    kinds = {}
    for s in stops:
        kinds[s.get('kind')] = kinds.get(s.get('kind'), 0) + 1
    rd = sum(P(e, 'reach_detected') for e in c); rn = sum(P(e, 'reach_never_detected') for e in c)
    pf = sum(e['outcomes'].get('plan_fail', 0) for e in c); dr = sum(e['outcomes'].get('dropped', 0) for e in c)
    print(f'  {a:9s} picks {picks:4d} | firm {firm:3d}  wood {wood:3d}  brushes {br:4d} ({br / max(picks, 1):.2f}/pick)  brushed fruit {bf:3d} '
          f'then picked {bp:3d} | stops {len(stops):3d} (ok {ok}) {kinds} mean charged {chg:.2f} s | plan_fail {pf:3d} dropped {dr:2d} | '
          f'detected {rd / max(rd + rn, 1):.0%} of reachable')
print('(4) health per arm, sums: start-state failures (plan_fail_instant + exec_start_retry_gave_up), settle waits / '
      'wait s / re-holds / failed, retreats failed, onsets')
for a in C:
    c = cv(C, a)
    ss = sum(Hh(e, 'plan_fail_instant') + Hh(e, 'exec_start_retry_gave_up') for e in c)
    print(f'  {a:9s} start-state {ss:3d} | settle {sum(Hh(e, "settle_waits") for e in c):4d} '
          f'{sum(Hh(e, "settle_wait_ms") for e in c) / 1000:6.1f} s {sum(Hh(e, "settle_rehold") for e in c):3d} '
          f'{sum(Hh(e, "settle_failed") for e in c):2d} | retreat failed {sum(Hh(e, "retreat_failed") for e in c):3d} | '
          f'onsets {sum(Hh(e, "shake_onsets") for e in c):3d}')
