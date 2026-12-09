"""Offline. [camera], the POSE level: learned vs heuristics (agri-ws-e1, written 2026-12-03 BEFORE any of these pose
results existed; only cam_rep_b was in, used as a test input). For the brief review on Sat 2026-12-05 (user) and
unchanged for both revisions:
  6-R124 (chain_cam1_r124): cam_rep_<c> (selector) | cam_short_<c> | cam_rand_<c> | cam_oracle_<c>
  6-R137 (chain_gate1_r137): g1_sel_<c>           | g1_short_<c>  | g1_rand_<c>  | g1_oracle_<c>
<c> = b (basket) / d (fruit to fruit). Order: nearest-first in every run. The selector = the full-knowledge pose
selector trained in 6-R88 (lowlevel_v4 / lowlevel_v4d_ft), EVALUATED under the camera (--policies-from 6-R88).
Trees 9000-9059 (validation). Fruit/h = sum picks * 3600 / sum (tree time + 30 s). 95% paired percentile bootstrap
over trees, 20,000 resamples (seed 0). Usage: pose_compare.py 6-R124|6-R137

PRE-SET READING (fixed now):
  - learned vs heuristic = selector - shortest (primary) and selector - random, per cycle:
      interval above 0 -> the learned selector beats the rule; below 0 -> the rule beats it; else no difference shown.
  - the ceiling: oracle - shortest (H_p) and oracle - selector. [oracle] is a bound, not a policy.
  - share of the ceiling the selector reaches: (selector - shortest) / (oracle - shortest), point only, and only
    when oracle - shortest's interval is above 0 (otherwise "no measurable ceiling").
  - sensitivity: without the known-gap trees (9054: start in collision at the first look, R134; 6-R124 also 9006,
    the stuck arm, R135).
  - run-to-run (6-R124 only): the selector's two nearest-first runs (cam_rep vs the rules run's nearest row).
  - the oracle's own log: how often the selector's and shortest's choices equal the oracle's (decisions with >= 2
    eligible poses, from the oracle run's per-decision records).
  - contacts per run (firm fruit, wood, brushes / pick, reverse-out stops) and, in 6-R137, step_away counters.
Nothing here changes a decision already taken: the camera pose selector (N5) is trained in both cycles whatever this
shows (user, 2026-12-01); this frames the learned-vs-heuristic result."""
import json
import os
import re
import sys

import numpy as np

REV = sys.argv[1] if len(sys.argv) > 1 else '6-R124'
ROOT = f'/home/eue/agri_ws/experiment_results/env{REV}/'
NAMES = {'6-R124': dict(sel='cam_rep', short='cam_short', rand='cam_rand', oracle='cam_oracle'),
         '6-R137': dict(sel='g1_sel', short='g1_short', rand='g1_rand', oracle='g1_oracle')}[REV]
RULES_RUN = {'b': 'cam_rules_b', 'd': 'cam_rules_d'} if REV == '6-R124' else {}
GAP = [9054, 9006] if REV == '6-R124' else [9054]
TREES = list(range(9000, 9060))
rng = np.random.default_rng(0)
B = rng.integers(0, 60, (20000, 60))


def curves_of(run):
    """The run's curves file (its job.log 'curves saved to'), its nearest-first records sorted by tree, and meta."""
    log = ROOT + f'supervise/{run}/job.log'
    if not os.path.exists(log):
        return None
    m = re.findall(r'curves saved to (\S+)', open(log, errors='replace').read())
    if not m or not os.path.exists(m[-1]):
        return None
    D = json.load(open(m[-1]))
    c = sorted(D['curves']['nearest'], key=lambda e: e['seed'])
    assert [e['seed'] for e in c] == TREES, f'{run}: trees {[e["seed"] for e in c][:3]}...'
    assert D.get('meta', {}).get('env_revision') == REV, f'{run}: revision {D.get("meta", {}).get("env_revision")}'
    return dict(path=m[-1], rec=c, meta=D.get('meta', {}),
                P=np.array([e['outcomes']['picked'] for e in c], float),
                T=np.array([e['ep_time'] + 30.0 for e in c], float))


def fh(x, i=None):
    P, T = (x['P'], x['T']) if i is None else (x['P'][i], x['T'][i])
    return 3600.0 * P.sum() / T.sum()


def diff(a, b, keep=None):
    """a - b in fruit/h over the kept trees, with the 95% paired bootstrap interval."""
    k = np.arange(60) if keep is None else np.array(keep)
    f = lambda i: fh(a, k[i]) - fh(b, k[i])
    Bk = B if keep is None else np.random.default_rng(1).integers(0, len(k), (20000, len(k)))   # fixed per call
    v = np.array([f(i) for i in Bk])
    lo, hi = np.percentile(v, [2.5, 97.5])
    return f(np.arange(len(k))), lo, hi


def verdict(d):
    return 'above 0' if d[1] > 0 else ('below 0' if d[2] < 0 else 'n.s.')


def fmt(d):
    return f'{d[0]:+6.1f} ({d[1]:+6.1f} to {d[2]:+6.1f}) {verdict(d)}'


def contacts(x):
    rec = x['rec']
    P = lambda e, k: (e.get('percept') or {}).get(k, 0) or 0
    H = lambda e, k: (e.get('health') or {}).get(k, 0) or 0
    picks = x['P'].sum()
    stops = [s for e in rec for s in (P(e, 'contact_stop_log') or [])]
    out = (f'firm fruit {sum(e["outcomes"].get("contact", 0) for e in rec)}, wood '
           f'{sum(P(e, "wood_contacts") + P(e, "carry_wood_contacts") for e in rec)}, brushes/pick '
           f'{sum(P(e, "brushes") for e in rec) / max(picks, 1):.2f}, reverse-out stops {len(stops)}')
    sa = {}
    for e in rec:
        for k, v in (e.get('health') or {}).items():
            if k.startswith('step_away'):
                sa[k] = sa.get(k, 0) + v
    if sa:
        sa_x = {}
        for e in rec:
            if e['seed'] in GAP:
                continue
            for k, v in (e.get('health') or {}).items():
                if k.startswith('step_away'):
                    sa_x[k] = sa_x.get(k, 0) + v
        out += f'\n      step away: {sa} | without {GAP}: {sa_x}'
    return out


def oracle_agreement(x):
    """From the oracle run's per-decision log: share of decisions (>= 2 eligible poses, no fallback) where the
    selector's / shortest's choice equals the oracle's."""
    n = s_eq = h_eq = 0
    for e in x['rec']:
        for d in e.get('oracle_decisions') or []:
            if d.get('fallback') or sum(bool(v) for v in d.get('eligible', [])) < 2:
                continue
            n += 1
            s_eq += int(d.get('selector') == d.get('oracle'))
            h_eq += int(d.get('shortest') == d.get('oracle'))
    return n, s_eq, h_eq


print(f'[camera] POSE LEVEL, revision {REV}, validation trees 9000-9059, nearest-first; fruit/h at tau 30 s; '
      f'95% paired bootstrap (20,000)')
for c, cyc in (('b', 'basket'), ('d', 'fruit to fruit')):
    X = {k: curves_of(f'{v}_{c}') for k, v in NAMES.items()}
    print(f'\n== [{cyc}] [camera] {REV}')
    for k, v in X.items():
        print(f'  {k:6s} ' + (f'{fh(v):6.1f} fruit/h, picks/tree {v["P"].mean():.2f}   ({os.path.relpath(v["path"], ROOT)})'
                              if v else 'not available yet'))
    S, H, Rn, O = X['sel'], X['short'], X['rand'], X['oracle']
    keep = [i for i, t in enumerate(TREES) if t not in GAP]
    if S and H:
        d = diff(S, H)
        print(f'  LEARNED vs HEURISTIC  selector - shortest  {fmt(d)}   | without {GAP}: {fmt(diff(S, H, keep))}')
    if S and Rn:
        print(f'                        selector - random    {fmt(diff(S, Rn))}   | without {GAP}: {fmt(diff(S, Rn, keep))}')
    if H and Rn:
        print(f'                        shortest - random    {fmt(diff(H, Rn))}')
    if O and H:
        hp = diff(O, H)
        print(f'  CEILING [oracle]      oracle - shortest    {fmt(hp)}   | without {GAP}: {fmt(diff(O, H, keep))}')
        if S:
            print(f'                        oracle - selector    {fmt(diff(O, S))}')
            if hp[1] > 0:
                print(f'                        share of the ceiling the selector reaches: '
                      f'{(fh(S) - fh(H)) / (fh(O) - fh(H)):+.0%} (point only)')
            else:
                print('                        no measurable ceiling (oracle - shortest interval not above 0)')
        n, s_eq, h_eq = oracle_agreement(O)
        if n:
            print(f'  oracle log: {n} decisions with >= 2 eligible poses; selector = oracle {s_eq / n:.0%}, '
                  f'shortest = oracle {h_eq / n:.0%}')
    if S and c in RULES_RUN:
        rr = curves_of(RULES_RUN[c])
        if rr:
            print(f'  run-to-run: selector {NAMES["sel"]}_{c} - {RULES_RUN[c]} nearest row  {fmt(diff(S, rr))}')
    for k, v in X.items():
        if v:
            print(f'  contacts {k:6s} ' + contacts(v))
