"""FORECAST-GREEDY READING (agreed trial 2026-12-13, ROBUSTNESS_PLAN; agri-ws-54 review 2026-12-14; agri-ws-17, FROZEN
before any fgreedy run and before Rule A is read; sha256 in ROBUSTNESS_PLAN beside frozen_v2). DESCRIPTIVE ONLY: no win
claims. Uses the frozen c1_order_rule_a.py v2 functions (data handling, gates) and the same paired percentile bootstrap
(120 trees, 20,000 resamples, seed 0).
ARMS (fruit to fruit, the C1 selector executing, --forecast live --forecast-k K, the same constants):
  fgreedy  runs o1_fgreedy_<c> (9000-9059) + o1_fgreedy_<c>_x (9400-9459), arm 'fgreedy': at each decision the legal
           fruit with the highest live forecast; ties by nearest distance; the same leaving rule / LEAVE handling and caps
           as nearest; carries on when every forecast is negative (skipping / leaving on a negative forecast is
           proposal (b), not fgreedy);
  nearest  o1_cal_<c> + _x (the calibration runs);
  learner  the Rule A learned order learner (the selected snapshot in o1_val_<c> + _x), when it exists.
REPORTED, per block (9000-9059, 9400-9459) and pooled (the pooled interval is the reading): fgreedy - nearest and
  learner - fgreedy on marketable fruit/h, fruit/h and G, with the MDE80; per-block sign disagreement -> "not consistent
  across tree sets".
EXPECTED RESULT, stated in advance: the F-CF first-decision hint is ~ +5 marketable fruit/h, below the 120-tree MDE
  (~ 11-12): fgreedy ~ nearest is the LIKELY outcome, and such a tie is NOT evidence that the estimate is useless.
Usage: c1_fgreedy_read.py d"""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location('ra', '/home/eue/agri_ws/experiment_results/env6-R137/analysis/c1_order_rule_a.py')
RA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RA)
cyc = sys.argv[1]
cal = [(f'o1_cal_{cyc}', RA.VAL), (f'o1_cal_{cyc}_x', RA.XTR)]
FG = RA.load([(f'o1_fgreedy_{cyc}', RA.VAL), (f'o1_fgreedy_{cyc}_x', RA.XTR)], 'fgreedy', cyc)
NE = RA.load(cal, 'nearest', cyc)
try:
    LE = RA.learned_of(cyc, False)
except (FileNotFoundError, TypeError):
    LE = None
print(f'== forecast-greedy [{"direct" if cyc == "d" else "basket"}] [camera] 6-R137 C1, the C1 selector executing: '
      f'DESCRIPTIVE (no win claims); expected: fgreedy ~ nearest (F-CF hint ~ +5 < MDE ~ 11-12)')
if FG is None or NE is None:
    sys.exit('fgreedy or nearest runs missing')
for f, _ in ((FG, 'fgreedy'), (NE, 'nearest')):
    m = RA.stats(f[0])
    print(f'  {_:8s} fruit/h {m[0]:6.1f}  marketable {m[1]:6.1f}  harvest {100 * m[2]:5.1f}%  G {m[3]:5.1f}')
pairs = [('fgreedy - nearest', FG, NE)] + ([('learner - fgreedy', LE, FG)] if LE is not None else [])
for label, A, B in pairs:
    signs = []
    for blk, sl in (('pooled 120', slice(0, 120)), ('9000-9059', slice(0, 60)), ('9400-9459', slice(60, 120))):
        d, lo, hi, se = RA.paired(A[0][sl], B[0][sl])
        print(f'  {label:17s} {blk:10s}: marketable {d[1]:+6.1f} [{lo[1]:+6.1f}, {hi[1]:+6.1f}] (MDE80 {2.8 * se:.1f})  '
              f'fruit/h {d[0]:+6.1f} [{lo[0]:+6.1f}, {hi[0]:+6.1f}]  G {d[3]:+5.1f} [{lo[3]:+5.1f}, {hi[3]:+5.1f}]')
        if blk != 'pooled 120':
            signs.append(d[1] > 0)
    if signs[0] != signs[1]:
        print(f'  {label}: the per-block signs disagree -> "not consistent across tree sets"')
if LE is None:
    print('  (the learner is not evaluated yet: learner - fgreedy is read when o1_val exists)')
