"""C1 order rules under the contact-aware objective (chain_c1_evals: c1_rules_b / c1_rules_d), [camera] 6-R137, 60 trees
9000-9059, pose rule SHORTEST. DESCRIPTIVE summary (agri-ws-17, 2026-12-07) + the order learner's rho (user 2026-12-06:
"Best rule's marketable rate" = the deterministic rule with the highest marketable fruit/h). Usage: c1_rules_summary.py b|d
Per rule: fruit/h, MARKETABLE fruit/h (picks - C1 contact cost), harvest fraction (picks / n_reach), contact EVENTS per
100 picks (firm F / wood W / brush B, the C1 definition), attempts ended by a contact, real-robot motion per pick
(contact_aware.motion_totals: tool path m, joint rad, motion s), and rule - nearest for fruit/h and marketable
(paired percentile bootstrap over trees, 20,000, seed 0, ratio of sums, tau 30)."""
import json, re, sys
import numpy as np
from orange_rl import contact_aware as CA
cyc = sys.argv[1]
R = '/home/eue/agri_ws/experiment_results/env6-R137/'
run = f'c1_rules_{cyc}'
path = re.findall(r'curves saved to (\S+)', open(R + f'supervise/{run}/job.log', errors='replace').read())[-1]
D = json.load(open(path)); C = D['curves']; meta = D['meta']
assert (meta.get('objective') or {}).get('objective_revision') == 'C1', meta.get('objective')
TAU = 30
def arr(a):
    c = sorted(C[a], key=lambda e: e['seed']); assert [e['seed'] for e in c] == list(range(9000, 9060))
    p = np.array([e['outcomes']['picked'] for e in c], float); t = np.array([e['ep_time'] for e in c], float)
    k = np.array([CA.contact_cost(CA.contact_events(e.get('percept'))) for e in c], float)
    return c, p, t, k
fph = lambda p, t: p.sum() * 3600 / (t.sum() + TAU * len(t))
idx = np.random.default_rng(0).integers(0, 60, (20000, 60))
def ci(f):
    v = np.array([f(i) for i in idx]); return np.percentile(v, [2.5, 97.5])
cn, pn, tn, kn = arr('nearest')
print(f'== {run} [camera] [{"basket" if cyc == "b" else "fruit to fruit"}] 6-R137, objective C1 (weights {CA.CONTACT_WEIGHTS}), '
      f'pose rule {meta.get("pose_rule")}, 60 trees\n   file {path}')
print(f'{"rule":9s} {"fruit/h":>7s} {"mkt f/h":>7s} {"harv":>5s} | F/100 W/100 B/100 ended/100 | m/pick rad/pick s/pick | '
      f'rule-nearest fruit/h (95%) | marketable (95%)')
best, bestv = None, -1e9
for a in C:
    c, p, t, k = arr(a)
    ev = np.array([CA.contact_events(e.get('percept')) for e in c], float).sum(0)
    ended = sum(e['outcomes'].get('contact', 0) for e in c)
    reach = sum(e['n_reach'] for e in c)
    mt = [CA.motion_totals(e.get('percept')) for e in c]
    mt = [m for m in mt if m]
    tool = sum(m['tool_m'] for m in mt); jr = sum(m['joint_rad'] for m in mt); ds = sum(m['dur_s'] for m in mt)
    P = p.sum()
    m_f = fph(p, t); m_m = fph(p - k, t)
    line = (f'{a:9s} {m_f:7.1f} {m_m:7.1f} {P / reach:5.3f} | {100 * ev[0] / P:5.1f} {100 * ev[1] / P:5.1f} {100 * ev[2] / P:5.1f} '
            f'{100 * ended / P:5.1f} | {tool / P:5.2f} {jr / P:6.2f} {ds / P:5.2f} |')
    if a != 'nearest':
        lo, hi = ci(lambda i: fph(p[i], t[i]) - fph(pn[i], tn[i])); d1 = m_f - fph(pn, tn)
        lo2, hi2 = ci(lambda i: fph(p[i] - k[i], t[i]) - fph(pn[i] - kn[i], tn[i])); d2 = m_m - fph(pn - kn, tn)
        line += f' {d1:+6.1f} ({lo:+.1f} to {hi:+.1f}) | {d2:+6.1f} ({lo2:+.1f} to {hi2:+.1f})'
    print(line)
    if a != 'random' and m_m > bestv:
        best, bestv = a, m_m
print(f'ORDER LEARNER rho (user: the best deterministic rule\'s marketable rate): {best} {bestv:.1f} marketable fruit/h '
      f'(chosen on these trees; a training parameter, not a claim)')
