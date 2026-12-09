"""KNOCK-OFF ESTIMATE (agri-ws-e1, 2026-12-06; user: "can we estimate this depending on contact severity?";
DEPLOYMENT_METRICS: offline, from the per-event contact logs, literature detachment forces + an assumed stiffness
range, method FROZEN (sha to agri-ws-17) before computing). DESCRIPTIVE: not in the reward, no decision rule.
[camera] 6-R137, trees 9000-9059, nearest-first; arms C / FK selector / shortest / random / oracle, both cycles.

MODEL, per contact_log event (depth d = how far the arm / gripper / held fruit reaches into the fruit, s = the
fruit's stem give = how far it can swing before the contact is firm, backing distance b if backed):
  - the fruit swings freely up to s: the stem carries only the pendulum load m*g*min(d, s)/s (m = 0.15 kg, a
    65 mm orange), at most ~1.5 N: brushes cannot detach a fruit in this model;
  - beyond s the stem is pulled sideways: F = k * (d_eff - s), d_eff = d + delta for a FIRM event (the simulated
    arm stops exactly where the contact becomes firm; a real arm overshoots by its stopping distance delta) and
    d for a brush (no stop);
  - BACKED (wood, or a wood-backed neighbour, behind it): the fruit is pinned at b (gap_wood; via a neighbour:
    gap_fruit + gap_chain), so the stem is loaded only up to b: F = k * max(0, min(d_eff, b) - s); the rest of the
    push compresses the fruit (bruising, already in the C1 damage weight);
  - P(knock-off) = P(F_det < F) with F_det lognormal, median F50, log-SD 0.25 (an assumption: the literature gives
    means, not spreads).
PARAMETERS (LITERATURE_CONTACT_WEIGHTS.md, 37858cd): F50 in {30, 60, 100} N (pull 66.6-99.3 N for Valencia, bend /
  twist not found -> 30 N as the low end); k in {0.5, 1.5, 5} N/mm (no citrus value found: ASSUMED band);
  delta in {0, 10, 20} mm (stopping overshoot of a real arm after contact detection: ASSUMED band; 0 = the sim).
  CENTRAL = (F50 60 N, k 1.5 N/mm, delta 10 mm). Reported: expected knocked-off fruit per 100 picks per arm at the
  centre, the min / max over the 27 combinations, and the number of combinations giving >= 1 per 100 picks.
LIMITS: quasi-static (no impact speed); the camera env's old logs tag the held fruit's contacts as 'path' (C1 logs
tag them 'carry'); the stem give s and the backing are the env's PROVISIONAL N12 estimates (rig test Q21d)."""
import itertools
import json
import re
import numpy as np
from math import erf, log, sqrt

BASE = '/home/eue/agri_ws/experiment_results/env6-R137/'
RUNS = {'basket': dict(C='n5_c_b', sel='g1_sel_b', short='g1_short_b', rand='g1_rand_b', oracle='g1_oracle_b'),
        'fruit to fruit': dict(C='n5_c_d', sel='g1_sel_d', short='g1_short_d', rand='g1_rand_d', oracle='g1_oracle_d')}
M_FRUIT, G, SIG = 0.15, 9.81, 0.25
F50S, KS, DELTAS = (30.0, 60.0, 100.0), (0.5, 1.5, 5.0), (0.0, 0.010, 0.020)
CENTRAL = (60.0, 1.5, 0.010)


def p_detach(F, F50):
    if F <= 0:
        return 0.0
    return 0.5 * (1.0 + erf((log(F) - log(F50)) / (SIG * sqrt(2.0))))


def stem_force(x, k_n_per_mm, delta):
    d, s = float(x['depth']), max(float(x['stem']), 1e-6)
    d_eff = d + (delta if x['firm'] else 0.0)
    if x.get('backed'):
        if x.get('via') == 'wood' and x.get('gap_wood') is not None:
            reach = min(d_eff, float(x['gap_wood']))
        elif x.get('via') == 'fruit' and x.get('gap_fruit') is not None and x.get('gap_chain') is not None:
            reach = min(d_eff, float(x['gap_fruit']) + float(x['gap_chain']))
        else:
            reach = min(d_eff, s)                      # backing distance unknown: no stem load beyond s
    else:
        reach = d_eff
    swing = M_FRUIT * G * min(reach, s) / s
    return swing + k_n_per_mm * 1000.0 * max(0.0, reach - s)


def load(run):
    log_ = open(BASE + f'supervise/{run}/job.log', errors='replace').read()
    D = json.load(open(re.findall(r'curves saved to (\S+)', log_)[-1]))
    assert D['meta'].get('env_revision') == '6-R137'
    c = sorted(D['curves']['nearest'], key=lambda e: e['seed'])
    assert [e['seed'] for e in c] == list(range(9000, 9060))
    return c


for cyc, runs in RUNS.items():
    print(f'== [{cyc}] [camera] 6-R137, 60 trees: expected knocked-off fruit per 100 picks (DESCRIPTIVE, assumptions above)')
    for arm, run in runs.items():
        c = load(run)
        picks = sum(e['outcomes']['picked'] for e in c)
        ev = [x for e in c for x in (e['percept'].get('contact_log') or [])]
        res = {}
        for F50, k, dl in itertools.product(F50S, KS, DELTAS):
            res[(F50, k, dl)] = 100.0 * sum(p_detach(stem_force(x, k, dl), F50) for x in ev) / picks
        v = np.array(list(res.values()))
        cen = res[CENTRAL]
        by = {lab: 100.0 * sum(p_detach(stem_force(x, CENTRAL[1], CENTRAL[2]), CENTRAL[0]) for x in ev if sel(x)) / picks
              for lab, sel in (('firm unbacked', lambda x: x['firm'] and not x.get('backed')),
                               ('backed', lambda x: x.get('backed')), ('brush', lambda x: not x['firm']))}
        print(f'  {arm:6s} picks {picks:3d}, events {len(ev):3d}: central {cen:5.2f}  (min {v.min():5.2f}, max {v.max():5.2f}; '
              f'>= 1 per 100 picks in {int((v >= 1.0).sum())}/27)  central by type: '
              + ', '.join(f'{k_} {b:.2f}' for k_, b in by.items()))
    s = load(runs['short'])
    ev = [x for e in s for x in (e['percept'].get('contact_log') or [])]
    picks = sum(e['outcomes']['picked'] for e in s)
    print('  shortest, by (F50 N, k N/mm, delta mm):')
    for F50 in F50S:
        print('    F50 %3.0f: ' % F50 + '  '.join(
            f'k{k:g}/d{dl * 1000:.0f} {100.0 * sum(p_detach(stem_force(x, k, dl), F50) for x in ev) / picks:5.2f}'
            for k, dl in itertools.product(KS, DELTAS)))
