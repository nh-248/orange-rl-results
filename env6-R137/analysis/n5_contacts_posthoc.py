"""POST-HOC, EXPLORATORY (agri-ws-e1, 2026-12-06, after the N5 / L1p reading R142; user question: "what if we report
the gains it has by creating less contacts/collisions/smarter approaches?"). Not a pre-set rule; the reading of N5 is
R142 (throughput). [camera] 6-R137, trees 9000-9059, nearest-first; C = the camera-trained pose selector (END model).
Per arm and cycle, contact RATES per pick (ratio of sums over trees) and per tree, and C - arm with the 95% paired
percentile bootstrap over trees (20,000, seed 0), as l1p_read.py. Contact counts as in l1p_read.py:
  firm fruit = outcomes.contact; wood = percept.wood_contacts + carry_wood_contacts; brushes = percept.brushes.
Contact thresholds are PROVISIONAL (R134; rig test Q21d waits for real fruit); no arm's reward penalised contacts."""
import json, re
import numpy as np
R = '/home/eue/agri_ws/experiment_results/env6-R137/'
RUNS = {'basket': dict(C='n5_c_b', sel='g1_sel_b', short='g1_short_b', rand='g1_rand_b', oracle='g1_oracle_b'),
        'fruit to fruit': dict(C='n5_c_d', sel='g1_sel_d', short='g1_short_d', rand='g1_rand_d', oracle='g1_oracle_d')}
P = lambda e, k: (e.get('percept') or {}).get(k, 0)
MET = {'firm fruit': lambda e: e['outcomes'].get('contact', 0),
       'wood': lambda e: P(e, 'wood_contacts') + P(e, 'carry_wood_contacts'),
       'brushes': lambda e: P(e, 'brushes')}


def load(run):
    log = open(R + f'supervise/{run}/job.log', errors='replace').read()
    D = json.load(open(re.findall(r'curves saved to (\S+)', log)[-1]))
    assert D['meta'].get('env_revision') == '6-R137'
    c = sorted(D['curves']['nearest'], key=lambda e: e['seed'])
    assert [e['seed'] for e in c] == list(range(9000, 9060))
    return c


idx = np.random.default_rng(0).integers(0, 60, (20000, 60))
for cyc, runs in RUNS.items():
    A = {k: load(v) for k, v in runs.items()}
    picks = {k: np.array([e['outcomes']['picked'] for e in c], float) for k, c in A.items()}
    print(f'== [{cyc}] [camera] 6-R137, 60 trees, nearest-first: contacts PER 100 PICKS (POST-HOC, exploratory)')
    for m, f in MET.items():
        cnt = {k: np.array([f(e) for e in c], float) for k, c in A.items()}
        rate = lambda k, i: 100 * cnt[k][i].sum() / picks[k][i].sum()
        al = np.arange(60)
        print(f'  {m:10s} ' + '  '.join(f'{k} {rate(k, al):5.1f} ({int(cnt[k].sum())})' for k in A))
        for k in ('short', 'rand', 'sel'):
            v = np.array([rate('C', i) - rate(k, i) for i in idx])
            lo, hi = np.percentile(v, [2.5, 97.5])
            print(f'      C - {k:5s} {rate("C", al) - rate(k, al):+6.1f} ({lo:+6.1f} to {hi:+6.1f})'
                  + ('   <- interval excludes 0' if lo > 0 or hi < 0 else ''))
