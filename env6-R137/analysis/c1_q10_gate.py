"""Q10 GATE: which FORECAST the camera order learner reads, per cycle (docs/READING_RULES_DRAFT.md §3a; Q10 AGREED by the
user 2026-12-09; written by agri-ws-17 2026-12-11, FROZEN before the calibration run exists; sha256 in ROBUSTNESS_PLAN).
Self-contained (does not import forecast_check.py, so a later change there cannot move this reading).

DATA: run o1_cal_<c> (run_order_contact_eval.py --perception [--direct] --pose-rule shortest --low-level <C1 END>
  --forecast rule --trees 60 --arms nearest,lam1.0), arm NEAREST, trees 9000-9059, percept forecast_log.
  Attempt = a fruit decision (not LEAVE). Realized gain r = picked - contact cost - rho * dt (fruit), rho = the C1
  selector's own learned marketable rate (its meta; basket 120.1, fruit to fruit 155.4 fruit/h).
STATISTIC: ranking accuracy = over all pairs of attempts within the same tree whose r differ, the share where the
  higher forecast had the higher r (forecast ties 1/2); 95% percentile bootstrap over trees (20,000, seed 0, ratio of
  sums). Versions: (a') a_rule (row[1]), (a) a_best (row[0]); (b) candidates printed for information only.
WHICH COMPARISON GATES: the pairs are attempts at DIFFERENT decision states of the same tree ("a higher forecast goes
  with a better outcome across the tree"). A forecast that only tracks the within-tree trend can pass without
  separating the fruit shown at ONE decision, which is what the learner uses; the agreed Q10 rule is kept as is, and
  F-CF (run_fcf_eval.py, same state, descriptive) is the within-decision check, reported beside it.
SANITY STOP (agri-ws-54 review): if (a') was read at the pose shortest actually executed in < 95% of the attempts,
  (a') does not measure what it claims: STOP, no decision.
RULE (Q10): forecast_mode = 'rule' if (a')'s CI lower bound > 50%; else 'best' if (a)'s lower bound > 50%; else NONE:
  the fallback (b) has no agreed definition yet (number of legal poses, or minus the shortest joint travel; note: the
  number of currently free poses is already an order-learner input) -> STOP, the user defines (b) (or switches the
  forecast off) before anything else. No switching between passing versions on score.
GATES (abort): META env 6-R137, objective C1 frozen weights, pose_rule shortest, META order_c1 present, forecast log
  version 1, seeds 9000-9059, the low level = the C1 END model of the cycle.
Also printed (descriptive): pays accuracy (forecast > 0 vs r > 0) with the base rate; the rule-pose match rate.
Output: c1_q10_gate_<c>.json {forecast_mode, numbers}.
Usage: c1_q10_gate.py b|d     |     c1_q10_gate.py --test <curves.json> [rho]   (pipeline test, NOT a reading)"""
import json
import os
import re
import sys

import numpy as np

BASE = '/home/eue/agri_ws/experiment_results/env6-R137/'
END = dict(b=BASE + 'lowlevel_v4pt_contact_lambda0.0_seed0_final', d=BASE + 'lowlevel_v4dpt_contact_lambda0.0_seed0_final')
SEEDS, NB = list(range(9000, 9060)), 20000
TEST = len(sys.argv) > 2 and sys.argv[1] == '--test'


def attempts(curves, rho_s):
    out = []
    for e in curves:
        for rec in (e.get('percept') or {}).get('forecast_log') or []:
            if rec.get('chosen') == 'leave':
                continue
            row = (rec.get('fruit') or {}).get(str(rec['chosen']))
            if row is None:
                continue
            r = float(rec['picked']) - float(rec.get('contact_cost', 0.0)) - rho_s * float(rec['dt'])
            out.append((int(e['seed']), row, r, rec.get('rule_pose_match')))
    return out


def counts(att, col, trees):
    by = {}
    for t, row, r, _ in att:
        if row[col] is not None:
            by.setdefault(t, []).append((float(row[col]), r))
    M = []
    for t in trees:
        xs = by.get(t, [])
        c = p = 0.0
        for a in range(len(xs)):
            for b in range(a + 1, len(xs)):
                (fa, ra), (fb, rb) = xs[a], xs[b]
                if ra == rb:
                    continue
                p += 1
                c += 0.5 if fa == fb else float((fa > fb) == (ra > rb))
        ok = sum((fa > 0) == (ra > 0) for fa, ra in xs)
        pos = sum(ra > 0 for _, ra in xs)
        M.append((c, p, ok, len(xs), pos))
    return np.array(M, float)


def ci(M, num, den):
    idx = np.random.default_rng(0).integers(0, len(M), (NB, len(M)))
    s = M.sum(0)
    pt = s[num] / s[den] if s[den] else np.nan
    b = np.array([M[i].sum(0) for i in idx])
    v = b[:, num] / np.maximum(b[:, den], 1e-12)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return pt, lo, hi


def gate(curves, rho, label):
    att = attempts(curves, rho / 3600.0)
    trees = sorted({e['seed'] for e in curves})
    match = [m for *_, m in att if m is not None]
    print(f'{label}\n  {len(att)} attempts on {len(trees)} trees; rho {rho:.1f} fruit/h; rule-pose match '
          f'{100 * np.mean(match) if match else float("nan"):.1f}% of {len(match)}')
    res = {}
    for name, col in (("a_rule (a')", 1), ('a_best (a)', 0), ('b: n_legal', 2), ('b: -shortest travel', 3)):
        rows = [(t, (list(row[:2]) + [row[2], None if row[3] is None else -row[3]]), r, m) for t, row, r, m in att]
        M = counts(rows, col, trees)
        pt, lo, hi = ci(M, 0, 1)
        line = f'  {name:22s} ranking accuracy {100 * pt:5.1f}% ({100 * lo:.1f} to {100 * hi:.1f}; {int(M[:, 1].sum())} pairs)'
        if col < 2:
            p2, lo2, hi2 = ci(M, 2, 3)
            line += f' | pays {100 * p2:.1f}% ({100 * lo2:.1f} to {100 * hi2:.1f}), base rate {100 * M[:, 4].sum() / M[:, 3].sum():.1f}%'
        print(line)
        res[name] = dict(ranking=pt, lo=lo, hi=hi, pairs=int(M[:, 1].sum()))
    if match and np.mean(match) < 0.95:
        print(f'  Q10 STOP: rule-pose match {100 * np.mean(match):.1f}% < 95%: (a\') is not read at the executed pose')
        return dict(forecast_mode=None, why='rule-pose match < 95%: STOP', results=res, attempts=len(att), rho=rho)
    if res["a_rule (a')"]['lo'] > 0.5:
        mode, why = 'rule', "(a') ranking accuracy lower bound > 50%"
    elif res['a_best (a)']['lo'] > 0.5:
        mode, why = 'best', "(a') failed; (a) lower bound > 50%"
    else:
        mode, why = None, "(a') and (a) failed: STOP, the user defines (b) or switches the forecast off"
    print(f'  Q10 DECISION: forecast_mode = {mode} ({why})')
    return dict(forecast_mode=mode, why=why, results=res, attempts=len(att), rho=rho)


if TEST:
    D = json.load(open(sys.argv[2]))
    rho = float(sys.argv[3]) if len(sys.argv) > 3 else 150.0
    for arm, cv in D['curves'].items():
        gate(cv, rho, f'TEST (not a reading) arm {arm}: {sys.argv[2]}')
else:
    cyc = sys.argv[1]
    log = open(BASE + f'supervise/o1_cal_{cyc}/job.log', errors='replace').read()
    path = re.findall(r'curves saved to (\S+)', log)[-1]
    D = json.load(open(path))
    meta = D['meta']
    ob = meta.get('objective') or {}
    assert meta.get('env_revision') == '6-R137', meta.get('env_revision')
    assert ob.get('objective_revision') == 'C1' and ob.get('contact_weights') == dict(firm=0.30, wood=0.125, brush=0.025), ob
    assert meta.get('pose_rule') == 'shortest', meta.get('pose_rule')
    assert (meta.get('order_c1') or {}).get('forecast_log_version') == 1, meta.get('order_c1')
    assert (meta.get('order_c1') or {}).get('forecast_mode') == 'rule', meta.get('order_c1')
    assert ('direct' in path) == (cyc == 'd'), path
    assert os.path.basename(str(meta.get('low_level', ''))).startswith(os.path.basename(END[cyc])), meta.get('low_level')
    cv = sorted(D['curves']['nearest'], key=lambda e: e['seed'])
    assert [e['seed'] for e in cv] == SEEDS, [e['seed'] for e in cv][:5]
    rho = float(json.load(open(END[cyc] + '_meta.json'))['rho_fruit_per_h'])
    out = gate(cv, rho, f'== Q10 gate [{"basket" if cyc == "b" else "direct"}] [camera] 6-R137 C1, o1_cal_{cyc} nearest, {path}')
    json.dump(dict(out, cycle=cyc, curves=path), open(BASE + f'analysis/c1_q10_gate_{cyc}.json', 'w'), indent=1, default=float)
