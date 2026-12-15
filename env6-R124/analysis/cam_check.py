"""Automatic check of one chain_cam1_r124 run (overnight auto-continue, user 2026-12-02: "yes agreed").
[camera], revision 6-R124, 60 trees 9000-9059. Usage: cam_check.py <curves.json> <run name>
Prints per arm: fruit/h (sum picks * 3600 / (sum tree time + 30 s per tree)), picks/tree, the lead over nearest-first of
the camera RULES run of the same cycle (paired over trees, 95% percentile bootstrap, 20,000), contacts, health.
Exit 1 (= hold for agri-ws-17, no hand-off) if a PRE-SET health limit fails:
  env_revision != 6-R124 | arms != the expected set (rules runs: every rule; other runs: nearest only; empty = fail) |
  per arm: trees != 60 (9000-9059) | instant plan failures (plan_fail_instant + exec_start_retry_gave_up; includes the
  start-state-in-collision ones; tree 9054 adds ~2-7 per arm) > 20 | settle failures > 10 | tree fallbacks > 0 |
  zero-pick trees > 6 (10%; a degraded simulator) | oscillation onsets > 10.
(agri-ws-e1 review 2026-12-02: the expected-arm, zero-pick and onset limits added before the first automatic hand-off.)
The ledger entry is written by agri-ws-17 in order the next morning; this file is the record until then."""
import json, os, re, sys, numpy as np
path, run = sys.argv[1], sys.argv[2]
# the results folder of THIS run (env<revision>/) and its revision: a run is checked against its own revision only
_m = re.search(r'(/home/eue/agri_ws/experiment_results/env(6-R\d+)/)', os.path.abspath(path))
A, REV = (_m.group(1), _m.group(2)) if _m else ('/home/eue/agri_ws/experiment_results/env6-R124/', '6-R124')
D = json.load(open(path)); C = D['curves']; meta = D.get('meta', {})
direct = meta.get('topology') == 'direct' or '_direct' in os.path.basename(path)
RULES = A + ('eval_v6_perception_touch_direct_llv4d_ft/eval_curves_v6_perception_touch_direct_llv4d_ft.json' if direct
             else 'eval_v6_perception_touch/eval_curves_v6_perception_touch.json')
R = json.load(open(RULES))['curves'] if os.path.exists(RULES) else {}
rng = np.random.default_rng(0)
fph = lambda p, t: p.sum() * 3600 / (t.sum() + 30 * len(t))
def pt(Cx, a):
    c = sorted(Cx[a], key=lambda e: e['seed'])
    return (np.array([e['seed'] for e in c]), np.array([e['outcomes']['picked'] for e in c], float),
            np.array([e['ep_time'] for e in c], float), c)
fails = []
EXPECT = {'cam_rules_b': {'nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'random'},
          'cam_rules_d': {'nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'random', 'tsp'}}
# (the rules-run lead column uses the rules run of the SAME revision folder; absent there -> no lead column)
EXPECT['c1_rules_b'] = EXPECT['cam_rules_b']; EXPECT['c1_rules_d'] = EXPECT['cam_rules_d']   # C1 re-runs (2026-12-06)
# the order-learner runs (chain_o2, agri-ws-17 2026-12-13; added after o1_cal_d held on the arm list): calibration =
# nearest + lam1.0; validation = learned-model arms only (the selected snapshot s<seed>@<step>, best learned<seed>,
# END final<seed>); the extra trees 9400-9459 for runs named *_x. The limits below are unchanged.
for _c in ('b', 'd'):
    EXPECT[f'o1_cal_{_c}'] = EXPECT[f'o1_cal_{_c}_x'] = {'nearest', 'lam1.0'}
    EXPECT[f'o1_calshort_{_c}'] = EXPECT[f'o1_calshort_{_c}_x'] = {'nearest', 'lam1.0'}
    EXPECT[f'o1_fgreedy_{_c}'] = EXPECT[f'o1_fgreedy_{_c}_x'] = {'fgreedy'}           # 2026-12-15, limits unchanged
if re.match(r'^o1_val', run):
    if not C or not all(re.match(r'^(learned\d+|final\d+|s\d+@\d+)$', a) for a in C) \
            or not any(re.match(r'^s\d+@\d+$', a) for a in C):
        fails.append(f'arms {sorted(C)}: expected the selected snapshot s<seed>@<step> (+ learned<seed> / final<seed>) only')
else:
    exp = EXPECT.get(run, {'nearest'})
    if set(C) != exp:
        fails.append(f'arms {sorted(C)} != expected {sorted(exp)}')
BASE_SEED = 9400 if (run.endswith('_x') or meta.get('trees') == 'extra 9400-9459') else 9000
if meta.get('env_revision') != REV:
    fails.append(f'env_revision {meta.get("env_revision")}')
print(f'== {run} [camera] [{"direct" if direct else "basket"}] {REV}; file {path}')
print(f'   meta: low level {meta.get("low_level")}, pose rule {meta.get("pose_rule", "learned")}, policies_from {meta.get("policies_from")}')
for a in C:
    s, p, t, c = pt(C, a)
    if len(s) != 60 or s.min() != BASE_SEED or s.max() != BASE_SEED + 59:
        fails.append(f'{a}: {len(s)} trees {s.min()}-{s.max()}')
    line = f'   {a:9s} fruit/h {fph(p, t):6.1f}  picks/tree {p.mean():.2f}'
    if 'nearest' in R and len(s) == 60:
        sn, pn, tn, _ = pt(R, 'nearest')
        if (sn == s).all():
            idx = rng.integers(0, 60, (20000, 60))
            v = np.array([fph(p[i], t[i]) - fph(pn[i], tn[i]) for i in idx]); lo, hi = np.percentile(v, [2.5, 97.5])
            line += f'  | - rules-run nearest ({fph(pn, tn):.1f}): {fph(p, t) - fph(pn, tn):+6.1f} ({lo:+.1f} to {hi:+.1f})'
    print(line)
    P = lambda e, k: (e.get('percept') or {}).get(k, 0)
    Hh = lambda e, k: (e.get('health') or {}).get(k, 0)
    stops = [x for e in c for x in (P(e, 'contact_stop_log') or [])]
    ss = sum(Hh(e, 'plan_fail_instant') + Hh(e, 'exec_start_retry_gave_up') for e in c)
    sf = sum(Hh(e, 'settle_failed') for e in c); fb = sum(Hh(e, 'tree_fallback') for e in c)
    z = int((p == 0).sum()); on = sum(Hh(e, 'shake_onsets') for e in c)
    print(f'             ended-by-contact {sum(e["outcomes"].get("contact", 0) for e in c)}  wood {sum(P(e, "wood_contacts") + P(e, "carry_wood_contacts") for e in c)}  '
          f'brushes {sum(P(e, "brushes") for e in c)}  stops {len(stops)} (reversed ok {sum(1 for x in stops if x.get("reverse_ok"))})  '
          f'plan_fail {sum(e["outcomes"].get("plan_fail", 0) for e in c)} | instant plan failures {ss}  settle failed {sf}  '
          f'fallbacks {fb}  zero-pick trees {z}  onsets {on}')
    if ss > 20: fails.append(f'{a}: instant plan failures {ss} > 20')
    if sf > 10: fails.append(f'{a}: settle failures {sf} > 10')
    if fb > 0: fails.append(f'{a}: tree fallbacks {fb}')
    if z > 6: fails.append(f'{a}: zero-pick trees {z} > 6')
    if on > 10: fails.append(f'{a}: onsets {on} > 10')
print('HEALTH LIMITS: ' + ('PASS' if not fails else 'FAIL: ' + '; '.join(fails)))
sys.exit(0 if not fails else 1)
