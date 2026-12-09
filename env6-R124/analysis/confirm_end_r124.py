"""Offline. [basket] [full knowledge], seed 0 of hier_v9if, validation trees 9000-9029, fruit/h at tau 30 s.
Confirmation of R126 (user 2026-11-30: "as this difference is within noise i'd rather go with this: optionally, re-run
the end model once for about an hour first"). Reading fixed BEFORE the confirmation run landed (agri-ws-e1 -> agri-ws-17):
  - 6-R124 side: per-tree MEAN of the two 6-R124 runs (eval_v6 = fk_b_s0, and the confirmation
    eval_v6_armsnearest-learned = confirm_end_b_s0), for nearest-first AND for the model;
    per-tree mean = mean picks / mean (T + tau) of the two runs, pooled over trees as usual.
  - 6-R88 side unchanged: the original nearest-first and model runs (env6-R88/eval_v6), as in R126.
  - shift = (model - nearest)_R124 two-run mean - (model - nearest)_R88; paired percentile bootstrap over trees (20,000).
  - DECISION (end model only): the retrain question reopens only if the 95% interval of the shift EXCLUDES 0;
    otherwise it closes as "not retrained (noise; R126 + confirmation)".
Secondary, NOT part of the decision: the same reading for save-best; the re-run's own leads; the run-to-run
differences within 6-R124 (confirmation - fk_b_s0) for nearest-first, end and save-best as a fresh noise check.
--selftest uses eval_v6 as the 'confirmation' too (run-to-run differences must be exactly 0)."""
import glob
import json
import sys

import numpy as np

R = '/home/eue/agri_ws/experiment_results/'
SELFTEST = '--selftest' in sys.argv
TAU, N = 30.0, 30
rng = np.random.default_rng(0)


def load(pattern):
    f = sorted(glob.glob(R + pattern))
    if not f:
        sys.exit(f'missing: {pattern} (confirmation not landed yet?)')
    return json.load(open(f[0]))['arms']


old = load('env6-R88/eval_v6/eval_baselines_partial_v6.json')
run_a = load('env6-R124/eval_v6/eval_baselines_partial_v6.json')
run_c = run_a if SELFTEST else load('env6-R124/eval_v6_armsnearest-learned/eval_baselines_partial*.json')

KEYS = {'save-best': 'model:hier_v9if_seed0.zip:1795196432', 'end': 'model:hier_v9if_final_seed0.zip:1795200181'}


def key(arms, k):
    """Same weights required: the arm key carries the file's mtime stamp after the last ':'."""
    if k in arms:
        return k
    same_name = [a for a in arms if a.rsplit(':', 1)[0] == k.rsplit(':', 1)[0]]
    sys.exit(f'{k} not found; same file name with another stamp (different weights?): {same_name}')


def get(arms, k):
    c = sorted(arms[key(arms, k)]['curves'], key=lambda r: r['seed'])
    seeds = [r['seed'] for r in c]
    if seeds != list(range(9000, 9000 + N)):
        sys.exit(f'{k}: trees {len(seeds)} != the 30 validation trees (incomplete run?)')
    return np.array([len(r['all_times']) for r in c], float), np.array([r['ep_time'] + TAU for r in c])


def mean2(x, y):
    return (x[0] + y[0]) / 2, (x[1] + y[1]) / 2


fh = lambda pt, i: 3600 * (pt[0].sum() / pt[1].sum() if i is None else pt[0][i].sum() / pt[1][i].sum())
B = [rng.integers(0, N, N) for _ in range(20000)]


def ci(f, a=0.05):
    bs = np.array([f(i) for i in B])
    return (f(None), *np.percentile(bs, [100 * a / 2, 100 * (1 - a / 2)]))


fmt = lambda c: f'{c[0]:+.1f} ({c[1]:+.1f} to {c[2]:+.1f})'
N_old, N_a, N_c = get(old, 'nearest'), get(run_a, 'nearest'), get(run_c, 'nearest')
N_m = mean2(N_a, N_c)
print('[basket] [full knowledge] seed 0, validation trees 9000-9029, fruit/h at tau 30 s'
      + ('   *** SELFTEST: confirmation = eval_v6 ***' if SELFTEST else ''))
print(f'nearest-first: 6-R88 {fh(N_old, None):.1f} | 6-R124 fk_b_s0 {fh(N_a, None):.1f}, confirmation {fh(N_c, None):.1f}, '
      f'two-run mean {fh(N_m, None):.1f}')

verdict = None
for name in ('end', 'save-best'):
    M_old, M_a, M_c = get(old, KEYS[name]), get(run_a, KEYS[name]), get(run_c, KEYS[name])
    M_m = mean2(M_a, M_c)
    lead_old = ci(lambda i: fh(M_old, i) - fh(N_old, i))
    lead_a = ci(lambda i: fh(M_a, i) - fh(N_a, i))
    lead_c = ci(lambda i: fh(M_c, i) - fh(N_c, i))
    lead_m = ci(lambda i: fh(M_m, i) - fh(N_m, i))
    shift = ci(lambda i: (fh(M_m, i) - fh(N_m, i)) - (fh(M_old, i) - fh(N_old, i)))
    shift_c = ci(lambda i: (fh(M_c, i) - fh(N_c, i)) - (fh(M_old, i) - fh(N_old, i)))
    tag = 'DECISION' if name == 'end' else 'secondary'
    print(f'\n--- {name} model ({KEYS[name]}) [{tag}] ---')
    print(f'  fruit/h: 6-R88 {fh(M_old, None):.1f} | 6-R124 fk_b_s0 {fh(M_a, None):.1f}, confirmation {fh(M_c, None):.1f}, '
          f'two-run mean {fh(M_m, None):.1f}')
    print(f'  lead over nearest-first: 6-R88 {fmt(lead_old)} | 6-R124 fk_b_s0 {fmt(lead_a)} | '
          f'confirmation {fmt(lead_c)} | two-run mean {fmt(lead_m)}')
    print(f'  shift of lead, two-run mean vs 6-R88 (pre-set reading): {fmt(shift)} -> '
          f'{"EXCLUDES 0" if shift[1] > 0 or shift[2] < 0 else "includes 0"}')
    print(f'  (for reference only: confirmation run alone vs 6-R88: {fmt(shift_c)})')
    if name == 'end':
        reopen = shift[2] < 0 or shift[1] > 0
        verdict = ('REOPENS: the retrain question goes back to the user' if reopen
                   else 'CLOSES: not retrained (noise; R126 + confirmation)')

print('\n--- run-to-run differences within 6-R124 (confirmation - fk_b_s0), same weights, same trees [secondary] ---')
for name, k in (('nearest-first', 'nearest'), ('end', KEYS['end']), ('save-best', KEYS['save-best'])):
    a, c = get(run_a, k), get(run_c, k)
    d = ci(lambda i: fh(c, i) - fh(a, i))
    print(f'  {name:14s} {fmt(d)}   (R114 noise floor, nearest-first replicate 95% half-width: +-6.7)')

print(f'\nDECISION (end model, 95% interval of the two-run-mean shift): {verdict}')
