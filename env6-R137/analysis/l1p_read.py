"""The PRE-SET L1p reading for N5 (the camera-trained pose selector C), revision 6-R137. Written by agri-ws-17 on
2026-12-04 BEFORE any C result existed (frozen by its sha in ROBUSTNESS_PLAN). Usage: l1p_read.py
Rule (user 2026-11-10, kept 2026-12-04 "Keep the 10 Nov rule", + the 2026-12-04 clause):
  per cycle, C = the END model of seed 0 (lowlevel_v4pt / v4dpt ..._seed0_final; named in advance: the trainer's
  best-vs-final selection uses trees 9000-9029, which overlap the comparison trees), evaluated nearest-first on the 60
  trees 9000-9059 (runs n5_c_b / n5_c_d). The other arms = the 6-R137 runs on the SAME trees: the full-knowledge
  selector (g1_sel), shortest (g1_short), random (g1_rand). BEST = the arm with the highest fruit/h on these trees.
  C WINS in a cycle if the paired 95% percentile bootstrap CI (trees, 20,000, seed 0) of C - BEST is above 0.
  Otherwise that cycle's low level becomes SHORTEST (named in advance, not "the best arm").
  A win only opens the follow-ups (seed 1, then control B, then control A), each on the user's go.
Also printed (descriptive): C - each arm, C vs [oracle] (g1_oracle, a bound), contacts (firm fruit, wood, brushes /
pick), and the same without tree 9054 (the dead-tree type, R134 / R137)."""
import json, os, re, sys
import numpy as np
R = '/home/eue/agri_ws/experiment_results/env6-R137/'
RUNS = {'b': dict(C='n5_c_b', sel='g1_sel_b', short='g1_short_b', rand='g1_rand_b', oracle='g1_oracle_b'),
        'd': dict(C='n5_c_d', sel='g1_sel_d', short='g1_short_d', rand='g1_rand_d', oracle='g1_oracle_d')}
fph = lambda p, t: p.sum() * 3600 / (t.sum() + 30 * len(t))
def load(run):
    log = open(R + f'supervise/{run}/job.log', errors='replace').read()
    path = re.findall(r'curves saved to (\S+)', log)[-1]
    D = json.load(open(path)); assert D['meta'].get('env_revision') == '6-R137', path
    c = sorted(D['curves']['nearest'], key=lambda e: e['seed'])
    assert [e['seed'] for e in c] == list(range(9000, 9060)), (run, len(c))
    return c
def arr(c, keep):
    c = [e for e in c if keep(e['seed'])]
    return np.array([e['outcomes']['picked'] for e in c], float), np.array([e['ep_time'] for e in c], float), c
def boot(f, n):
    idx = np.random.default_rng(0).integers(0, n, (20000, n)); v = np.array([f(i) for i in idx])
    return f(np.arange(n)), *np.percentile(v, [2.5, 97.5])
P = lambda e, k: (e.get('percept') or {}).get(k, 0)
for cyc, name in (('b', 'basket'), ('d', 'fruit to fruit')):
    runs = {k: load(v) for k, v in RUNS[cyc].items()}
    print(f'== [{name}] [camera] 6-R137, trees 9000-9059, nearest-first; C = {RUNS[cyc]["C"]} (END model, seed 0)')
    for lab, keep in (('all 60 trees', lambda s: True), ('without 9054', lambda s: s != 9054)):
        A = {k: arr(v, keep) for k, v in runs.items()}
        n = len(A['C'][0])
        best = max(('sel', 'short', 'rand'), key=lambda k: fph(A[k][0], A[k][1]))
        print(f'  [{lab}] ' + '  '.join(f'{k} {fph(A[k][0], A[k][1]):.1f}' for k in ('C', 'sel', 'short', 'rand', 'oracle')))
        for k in ('sel', 'short', 'rand', 'oracle'):
            d, lo, hi = boot(lambda i, k=k: fph(A['C'][0][i], A['C'][1][i]) - fph(A[k][0][i], A[k][1][i]), n)
            tag = ' <- BEST other arm' if k == best else (' [oracle] bound' if k == 'oracle' else '')
            print(f'    C - {k:6s} {d:+6.1f} ({lo:+6.1f} to {hi:+6.1f}){tag}')
        if lab == 'all 60 trees':
            d, lo, hi = boot(lambda i: fph(A['C'][0][i], A['C'][1][i]) - fph(A[best][0][i], A[best][1][i]), n)
            win = lo > 0
            print(f'  L1p READING [{name}]: C - BEST ({best}) {d:+.1f} ({lo:+.1f} to {hi:+.1f}) -> '
                  + ('C WINS: follow-ups (seed 1, control B, control A) on the user\'s go' if win
                     else 'NO WIN: the low level in this cycle becomes SHORTEST'))
    for k in ('C', 'sel', 'short', 'rand'):
        c = runs[k]; picks = sum(e['outcomes']['picked'] for e in c)
        print(f'    contacts {k:6s} firm fruit {sum(e["outcomes"].get("contact", 0) for e in c):3d}  '
              f'wood {sum(P(e, "wood_contacts") + P(e, "carry_wood_contacts") for e in c):3d}  '
              f'brushes/pick {sum(P(e, "brushes") for e in c) / max(picks, 1):.2f}')
