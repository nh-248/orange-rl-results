"""Offline, POST-HOC (agri-ws-e1, 2026-12-04, after reading R139; not part of pose_compare's pre-set reading).
[camera] pose level: how often would a RANDOM eligible pose equal the oracle's pick? Chance = mean over decisions of
1 / (number of eligible poses), the same decisions pose_compare counts (>= 2 eligible, no fallback). Compared with
the selector's and shortest's agreement. Agreement is per decision and clustered by tree: a descriptive figure, not a
test. Usage: oracle_chance_agreement.py 6-R124|6-R137"""
import json
import re
import sys

REV = sys.argv[1] if len(sys.argv) > 1 else '6-R124'
ROOT = f'/home/eue/agri_ws/experiment_results/env{REV}/'
RUN = {'6-R124': 'cam_oracle', '6-R137': 'g1_oracle'}[REV]
for c, cyc in (('b', 'basket'), ('d', 'fruit to fruit')):
    log = open(ROOT + f'supervise/{RUN}_{c}/job.log', errors='replace').read()
    D = json.load(open(re.findall(r'curves saved to (\S+)', log)[-1]))
    assert D.get('meta', {}).get('env_revision') == REV
    n = chance = s_eq = h_eq = 0
    per_tree = []
    for e in D['curves']['nearest']:
        k = m = 0
        for d in e.get('oracle_decisions') or []:
            ne = sum(bool(v) for v in d.get('eligible', []))
            if d.get('fallback') or ne < 2:
                continue
            n += 1; chance += 1.0 / ne
            s_eq += int(d.get('selector') == d.get('oracle')); h_eq += int(d.get('shortest') == d.get('oracle'))
            k += 1; m += int(d.get('selector') == d.get('oracle'))
        if k:
            per_tree.append((k, m))
    print(f'[{cyc}] [camera] {REV} {RUN}_{c}: {n} decisions on {len(per_tree)} trees; random = oracle '
          f'{chance / n:.0%} (expected), selector = oracle {s_eq / n:.0%}, shortest = oracle {h_eq / n:.0%}')
