"""RULE A WORDING TABLE (companion to the frozen c1_order_rule_a.py v2, d52958ae; agri-ws-54 review 2026-12-14, after R151
showed lam1.0's lead over nearest-first does not replicate on new trees; agri-ws-17, FROZEN before o1_val exists; sha256
in ROBUSTNESS_PLAN beside frozen_v2). The frozen Rule A verdict is left as it is; this script fixes how the result is
WORDED, using the same data handling (it imports the frozen script's functions) and the same paired percentile bootstrap
(the 120 trees, 20,000 resamples, seed 0).
For each comparator X in {lam1.0 (the frozen comparator), nearest (the strongest heuristic on these trees, R151)}:
  WIN_X = marketable CI lower bound > 0 AND fruit/h point difference >= -10 AND G point difference <= +5 (the headline
  criteria 1 / 2 / 4 of Rule A v2).
Wording (conjunctive, so no multiplicity correction):
  (A) WIN_lam1.0 and WIN_nearest -> "the learned order beats both the frozen comparator and the strongest heuristic on
      these trees" (the ONLY case supporting "learned beats heuristics");
  (B) WIN_lam1.0, not WIN_nearest, nearest marketable CI includes 0 (or criteria 2 / 4 fail against nearest) ->
      "beats the pre-registered comparator, but is not distinguishable from nearest-first; no claim of beating the
      heuristics";
  (C) WIN_lam1.0 and the learner - nearest marketable CI is entirely < 0 -> "the frozen win reflects a weak comparator;
      nearest-first is better";
  (D) not WIN_lam1.0 -> the bound against BOTH: "adds no more than X marketable fruit/h vs lam1.0 / Y vs nearest" (X, Y =
      the upper 95% bounds), with the MDE80.
Per block (9000-9059, 9400-9459) and pooled are reported for both comparators. THE POOLED 120-TREE INTERVAL IS THE VERDICT.
If the per-block signs of the marketable difference disagree for a comparator, add "not consistent across tree sets". No
block is dropped or preferred afterwards (R151: the blocks already disagree for lam1.0 - nearest, z ~ 2.8).
--dry-run: the pipeline on the calibration runs (learned := nearest of o1_cal); no wording verdict.
Usage: c1_order_rule_a_wording.py d   |   c1_order_rule_a_wording.py d --dry-run"""
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location('ra', '/home/eue/agri_ws/experiment_results/env6-R137/analysis/c1_order_rule_a.py')
RA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RA)                              # frozen v2 (d52958ae); DRY follows --dry-run
cyc = sys.argv[1]
DRY = '--dry-run' in sys.argv
cal = [(f'o1_cal_{cyc}', RA.VAL), (f'o1_cal_{cyc}_x', RA.XTR)]
L = RA.load(cal, 'nearest', cyc) if DRY else RA.learned_of(cyc, False)
comps = dict(lam=RA.load(cal, 'lam1.0', cyc), nearest=RA.load(cal, 'nearest', cyc))
tag = 'DRY RUN (no wording verdict) | ' if DRY else ''
print(f'== {tag}Rule A wording table [{"direct" if cyc == "d" else "basket"}], learner vs lam1.0 and vs nearest; '
      f'paired bootstrap over trees (20,000, seed 0)')
res = {}
for name, C in comps.items():
    a, b = L[0], C[0]
    for blk, sl in (('pooled 120', slice(0, 120)), ('9000-9059', slice(0, 60)), ('9400-9459', slice(60, 120))):
        d, lo, hi, se = RA.paired(a[sl], b[sl])
        win = lo[1] > 0 and d[0] >= -RA.X and d[3] <= RA.Z
        print(f'  {tag}learner - {name:7s} {blk:10s}: marketable {d[1]:+6.1f} [{lo[1]:+6.1f}, {hi[1]:+6.1f}] (MDE80 '
              f'{2.8 * se:.1f})  fruit/h {d[0]:+6.1f}  G {d[3]:+5.1f}  harvest {100 * d[2]:+5.1f} pts  -> criteria 1/2/4 {win}')
        res[(name, blk)] = dict(d=d, lo=lo, hi=hi, se=se, win=win)
    s1, s2 = np.sign(res[(name, '9000-9059')]['d'][1]), np.sign(res[(name, '9400-9459')]['d'][1])
    if s1 != s2:
        print(f'  {tag}vs {name}: the per-block signs disagree -> "not consistent across tree sets"')
wl, wn = res[('lam', 'pooled 120')]['win'], res[('nearest', 'pooled 120')]['win']
n = res[('nearest', 'pooled 120')]
if wl and wn:
    case, text = 'A', 'the learned order beats both the frozen comparator and the strongest heuristic on these trees'
elif wl and n['hi'][1] < 0:
    case, text = 'C', 'the frozen win reflects a weak comparator; nearest-first is better'
elif wl:
    case, text = 'B', ('beats the pre-registered comparator, but is not distinguishable from nearest-first; no claim of '
                       'beating the heuristics')
else:
    case, text = 'D', (f'adds no more than {res[("lam", "pooled 120")]["hi"][1]:+.1f} marketable fruit/h vs lam1.0 / '
                       f'{n["hi"][1]:+.1f} vs nearest (upper 95% bounds; MDE80 {2.8 * n["se"]:.1f})')
print(f'  {tag}WORDING ({case}): {text}' + ('' if not DRY else '  [dry run: not a reading]'))
