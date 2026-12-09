"""Sanity checks run BESIDE the frozen attention_gate_b.py (sha256 bbe8b2278ab52094), not part of it (agri-ws-e1's review,
2026-12-07: "don't unfreeze; run once beside the reading and quote in the ledger"). The same checks c1_win_rule.py fc73335f makes:
  - META env_revision 6-R137; objective C1 with the frozen weights; motion_log_version >= 2;
  - per tree, in the nearest and tsp arms: percept contact_cost = the recomputed C1 cost K (|diff| < 1e-9).
Usage: attention_gate_b_sanity.py   (reads the same c1_rules_d curves file as the gate)"""
import json, re
from orange_rl import contact_aware as CA

R = '/home/eue/agri_ws/experiment_results/env6-R137/'
path = re.findall(r'curves saved to (\S+)', open(R + 'supervise/c1_rules_d/job.log', errors='replace').read())[-1]
D = json.load(open(path)); meta = D['meta']; ob = meta.get('objective') or {}
assert meta.get('env_revision') == '6-R137', meta.get('env_revision')
assert ob.get('objective_revision') == 'C1' and ob.get('contact_weights') == dict(firm=0.30, wood=0.125, brush=0.025), ob
assert int(ob.get('motion_log_version', 1)) >= 2, 'motion log v1'
worst = 0.0
for a in ('nearest', 'tsp'):
    for e in D['curves'][a]:
        pc = e['percept']
        d = abs(CA.contact_cost(CA.contact_events(pc)) - float(pc['contact_cost']))
        assert d < 1e-9, (a, e['seed'], d)
        worst = max(worst, d)
print(f'SANITY PASS {path}: env 6-R137, C1 frozen weights, motion_log_version {ob.get("motion_log_version")}, '
      f'percept contact_cost = recomputed K on every nearest / tsp tree (max |diff| {worst:.1e})')
