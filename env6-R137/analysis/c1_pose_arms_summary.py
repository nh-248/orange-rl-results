"""C1 POSE ARMS under the contact-aware objective (chain_c1_evals: c1_rand / c1_sel / c1_oracle, cycles b and d),
[camera] 6-R137, 60 trees 9000-9059, order NEAREST-first. DESCRIPTIVE summary (agri-ws-17, 2026-12-08), not a win rule
(the C1 win rule c1_win_rule.py is for the C1-trained pose selector, c1_ll_b/d).
Reference = pose rule SHORTEST: the nearest arm of c1_rules_<cyc> (same trees, same order, same low level).
Arms: rand = random eligible pose; sel = the pose selector trained before C1 (default selector, --policies-from 6-R88 for
basket; lowlevel_v4d_ft_lambda0.0_seed0_selected for fruit to fruit); oracle = the per-attempt oracle pose (ceiling).
Per arm: fruit/h, MARKETABLE fruit/h (picks - C1 contact cost), harvest fraction (picks / n_reach), contact EVENTS per 100
picks (firm F / wood W / brush B, the C1 definition), attempts ended by a contact, motion per pick (contact_aware.motion_totals),
and arm - shortest for fruit/h and marketable (paired percentile bootstrap over trees, 20,000, seed 0, ratio of sums, tau 30).
Usage: c1_pose_arms_summary.py b|d"""
import json, re, sys
import numpy as np
from orange_rl import contact_aware as CA
cyc = sys.argv[1]
R = '/home/eue/agri_ws/experiment_results/env6-R137/'
TAU = 30


def load(run, arm='nearest'):
    path = re.findall(r'curves saved to (\S+)', open(R + f'supervise/{run}/job.log', errors='replace').read())[-1]
    D = json.load(open(path)); meta = D['meta']
    assert meta.get('env_revision') == '6-R137', meta.get('env_revision')
    assert (meta.get('objective') or {}).get('objective_revision') == 'C1', meta.get('objective')
    assert '_contact/' in path and (('direct' in path) == (cyc == 'd')), path
    c = sorted(D['curves'][arm], key=lambda e: e['seed']); assert [e['seed'] for e in c] == list(range(9000, 9060))
    p = np.array([e['outcomes']['picked'] for e in c], float); t = np.array([e['ep_time'] for e in c], float)
    k = np.array([CA.contact_cost(CA.contact_events(e.get('percept'))) for e in c], float)
    return path, meta.get('pose_rule'), c, p, t, k


fph = lambda p, t: p.sum() * 3600 / (t.sum() + TAU * len(t))
idx = np.random.default_rng(0).integers(0, 60, (20000, 60))
def ci(f):
    v = np.array([f(i) for i in idx]); return np.percentile(v, [2.5, 97.5])


runs = [('shortest', f'c1_rules_{cyc}'), ('rand', f'c1_rand_{cyc}'), ('sel', f'c1_sel_{cyc}'), ('oracle', f'c1_oracle_{cyc}')]
print(f'== C1 pose arms [camera] [{"basket" if cyc == "b" else "fruit to fruit"}] 6-R137, objective C1 '
      f'(weights {CA.CONTACT_WEIGHTS}), order nearest, 60 trees 9000-9059')
print(f'{"arm":8s} {"fruit/h":>7s} {"mkt f/h":>7s} {"harv":>5s} | F/100 W/100 B/100 ended/100 | m/pick rad/pick s/pick | '
      f'arm-shortest fruit/h (95%) | marketable (95%)')
ref = None
for name, run in runs:
    path, rule, c, p, t, k = load(run)
    ev = np.array([CA.contact_events(e.get('percept')) for e in c], float).sum(0)
    ended = sum(e['outcomes'].get('contact', 0) for e in c)
    reach = sum(e['n_reach'] for e in c)
    mt = [m for m in (CA.motion_totals(e.get('percept')) for e in c) if m]
    tool = sum(m['tool_m'] for m in mt); jr = sum(m['joint_rad'] for m in mt); ds = sum(m['dur_s'] for m in mt)
    P = p.sum(); m_f = fph(p, t); m_m = fph(p - k, t)
    line = (f'{name:8s} {m_f:7.1f} {m_m:7.1f} {P / reach:5.3f} | {100 * ev[0] / P:5.1f} {100 * ev[1] / P:5.1f} {100 * ev[2] / P:5.1f} '
            f'{100 * ended / P:5.1f} | {tool / P:5.2f} {jr / P:6.2f} {ds / P:5.2f} |')
    if ref is None:
        ref = (p, t, k)
    else:
        pn, tn, kn = ref
        lo, hi = ci(lambda i: fph(p[i], t[i]) - fph(pn[i], tn[i])); d1 = m_f - fph(pn, tn)
        lo2, hi2 = ci(lambda i: fph(p[i] - k[i], t[i]) - fph(pn[i] - kn[i], tn[i])); d2 = m_m - fph(pn - kn, tn)
        line += f' {d1:+6.1f} ({lo:+.1f} to {hi:+.1f}) | {d2:+6.1f} ({lo2:+.1f} to {hi2:+.1f})'
    print(line + f'   [{run}, pose_rule {rule}]')
    print(f'         file {path}')
