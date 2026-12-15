"""Q10 GATE v2: which FORECAST the camera order learner reads (docs/READING_RULES_DRAFT.md §3a; user decisions 2026-12-09 /
2026-12-11; ledger R150; agri-ws-17 2026-12-11, RE-FROZEN before the calibration run exists, replacing v1 18563ae5,
which was frozen for the shortest pose level; sha256 in ROBUSTNESS_PLAN). Self-contained (no forecast_check import).

POSE LEVEL: the C1 selector executes (R150). The forecasts (order_c1_env forecast log v2, per shown fruit):
  live = the selector's max Q on K live execution replays / 10 (row[5]; the actor's own value, R150);
  best = its max Q on the census observation / 10 (row[0]; R53);
  (b) candidates (number of legal poses row[2], minus the shortest travel row[3]): printed for information only.
DATA: runs o1_cal_<c> (9000-9059) + o1_cal_<c>_x (9400-9459), run_order_contact_eval.py, the selector executing, the C1
  END selector, --forecast live --forecast-k K, --arms nearest,lam1.0; arm NEAREST, 120 trees.
TWO TARGETS (agri-ws-54, A2):
  r_HL  = picked - option contact cost - rho_HL * dt_option (incl. a failure's escape and the end stow): what the order
          learner experiences; rho_HL = c1_order_constants_<c>.json. RANKING is scored on r_HL.
  r_sel = picked - option contact cost - rho_sel * sum(ll_dt) (the attempt as the selector's reward saw it);
          rho_sel = the selector's meta rho. CALIBRATION / pays accuracy is scored on r_sel (descriptive).
PRIMARY STATISTIC (user 2026-12-11, A1): ranking accuracy over CONSECUTIVE attempts within a tree (fruit decisions k and
  k+1, LEAVE excluded): nearly the same state (one fruit gone, the arm one move along), so the within-tree trend (easy
  fruit first) cannot carry it. Pairs with equal r_HL are excluded; forecast ties count 1/2. 95% percentile bootstrap
  over trees, 20,000, seed 0, ratio of sums. The all-pairs-within-tree accuracy is printed as descriptive only.
  Passing is evidence of SOME signal, not of usefulness (Rule C measures value). F-CF (same state) is the within-decision
  check, descriptive.
SANITY (distributional; replaces v1's "rule-pose match >= 95%", unattainable under stochastic IK): per attempt,
  exec_match = the replay's pose (draw 1) == the executed pose, self_match = draw 1 == draw 2 (one more independent
  replay). If the replay is faithful the two rates agree. PASS if the bootstrap CI (over trees) of
  mean(exec_match) - mean(self_match) contains 0 OR the point difference is within +-5 points. FAIL -> STOP (the replay is
  not faithful: a bug). N = 0 attempts with both -> STOP.
K: META order_c1.forecast_k must equal the K decided by the pre-set reliability rule on the IK diagnostic (R150: K = 1 if
  var_between / (var_between + var_within) >= 0.9, else 3), recorded in c1_ik_K_<c>.json.
RULE (Q10): forecast_mode = 'live' if live's consecutive-pair ranking accuracy CI lower bound > 50%; else 'best' if
  best's is; else NONE -> STOP (the fallback (b) has no agreed definition; the user decides). No switching between
  passing versions on score.
GATES (abort): META env 6-R137, objective C1 frozen weights, no pose_rule (the selector), low_level = the cycle's C1 END,
  order_c1 forecast_mode 'live' + forecast_log_version 2 + forecast_k = K, seeds exactly 9000-9059 / 9400-9459.
Output: c1_q10_gate_<c>.json {forecast_mode, K, numbers}.
Usage: c1_q10_gate.py d|b     |     c1_q10_gate.py --test <curves.json> <rho_HL> <rho_sel>   (pipeline test, NOT a reading)"""
import json
import re
import sys

import numpy as np

BASE = '/home/eue/agri_ws/experiment_results/env6-R137/'
END = dict(b='lowlevel_v4pt_contact_lambda0.0_seed0_final', d='lowlevel_v4dpt_contact_lambda0.0_seed0_final')
NB = 20000
COL = dict(live=5, best=0, b_legal=2, b_short=3)
TEST = len(sys.argv) > 2 and sys.argv[1] == '--test'


def attempts(curves, rho_hl, rho_sel):
    """{tree: [(k, row, r_HL, r_sel, exec_match, self_match)]} for every fruit decision, in decision order."""
    out = {}
    for e in curves:
        L = []
        for rec in (e.get('percept') or {}).get('forecast_log') or []:
            if rec.get('chosen') == 'leave':
                continue
            row = (rec.get('fruit') or {}).get(str(rec['chosen']))
            if row is None:
                continue
            base = float(rec['picked']) - float(rec.get('contact_cost', 0.0))
            L.append((int(rec['k']), row, base - rho_hl / 3600.0 * float(rec['dt']),
                      base - rho_sel / 3600.0 * float(rec.get('ll_dt', rec['dt'])),
                      rec.get('exec_match'), rec.get('self_match')))
        out[int(e['seed'])] = sorted(L, key=lambda x: x[0])
    return out


def fval(row, name):
    v = row[COL[name]]
    if v is None:
        return None
    return -float(v) if name == 'b_short' else float(v)


def pair_counts(att, name, trees, consecutive):
    M = []
    for t in trees:
        xs = [(fval(row, name), rh) for _k, row, rh, _rs, _e, _s in att.get(t, [])]
        pairs = [(a, a + 1) for a in range(len(xs) - 1)] if consecutive else \
            [(a, b) for a in range(len(xs)) for b in range(a + 1, len(xs))]
        c = p = 0.0
        for a, b in pairs:
            (fa, ra), (fb, rb) = xs[a], xs[b]
            if ra == rb or fa is None or fb is None:
                continue
            p += 1
            c += 0.5 if fa == fb else float((fa > fb) == (ra > rb))
        M.append((c, p))
    return np.array(M, float)


def boot_ratio(M, idx):
    s = M.sum(0)
    pt = s[0] / s[1] if s[1] else np.nan
    b = np.array([M[i].sum(0) for i in idx])
    v = b[:, 0] / np.maximum(b[:, 1], 1e-12)
    return pt, *np.percentile(v, [2.5, 97.5])


def gate(att, label, K):
    trees = sorted(att)
    idx = np.random.default_rng(0).integers(0, len(trees), (NB, len(trees)))
    n_att = sum(len(v) for v in att.values())
    print(f'{label}\n  {n_att} attempts on {len(trees)} trees; K = {K}')
    # sanity (distributional)
    E = np.array([[sum(1 for *_, em, sm in att[t] if em is not None and sm is not None),
                   sum(1 for *_, em, sm in att[t] if em is not None and sm is not None and em),
                   sum(1 for *_, em, sm in att[t] if em is not None and sm is not None and sm)] for t in trees], float)
    N = int(E[:, 0].sum())
    if N == 0:
        print('  Q10 STOP: no attempt carries both exec_match and self_match (N = 0)')
        return dict(forecast_mode=None, why='N = 0: STOP')
    d_pt = (E[:, 1].sum() - E[:, 2].sum()) / N
    db = np.array([(E[i, 1].sum() - E[i, 2].sum()) / max(E[i, 0].sum(), 1e-12) for i in idx])
    dlo, dhi = np.percentile(db, [2.5, 97.5])
    faithful = (dlo <= 0 <= dhi) or abs(d_pt) <= 0.05
    print(f'  replay-vs-execution pose match {100 * E[:, 1].sum() / N:.1f}%, replay-vs-replay {100 * E[:, 2].sum() / N:.1f}% '
          f'of N = {N}: difference {100 * d_pt:+.1f} pts (95% {100 * dlo:+.1f} to {100 * dhi:+.1f}) -> '
          f'{"FAITHFUL" if faithful else "NOT FAITHFUL"}')
    res = {}
    for name in ('live', 'best', 'b_legal', 'b_short'):
        pt, lo, hi = boot_ratio(pair_counts(att, name, trees, True), idx)
        pa, la, ha = boot_ratio(pair_counts(att, name, trees, False), idx)
        npairs = int(pair_counts(att, name, trees, True)[:, 1].sum())
        line = (f'  {name:8s} CONSECUTIVE-pair ranking (r_HL) {100 * pt:5.1f}% ({100 * lo:.1f} to {100 * hi:.1f}; '
                f'{npairs} pairs) | all pairs (descriptive) {100 * pa:.1f}% ({100 * la:.1f} to {100 * ha:.1f})')
        if name in ('live', 'best'):
            xs = [(fval(row, name), rs) for t in trees for _k, row, _rh, rs, _e, _s in att[t] if fval(row, name) is not None]
            if xs:
                fx, rx = np.array(xs).T
                ok = np.mean((fx > 0) == (rx > 0))
                qs = np.quantile(fx, np.linspace(0, 1, 6))
                cal = [(float(fx[(fx >= qs[j]) & (fx <= qs[j + 1])].mean()), float(rx[(fx >= qs[j]) & (fx <= qs[j + 1])].mean()))
                       for j in range(5) if ((fx >= qs[j]) & (fx <= qs[j + 1])).any()]
                line += (f'\n           calibration on r_sel (descriptive): pays accuracy {100 * ok:.1f}%, base rate '
                         f'{100 * np.mean(rx > 0):.1f}%; bins ' + '; '.join(f'{a:+.2f}->{b:+.2f}' for a, b in cal))
        print(line)
        res[name] = dict(ranking=pt, lo=lo, hi=hi, pairs=npairs, all_pairs=pa)
    if not faithful:
        mode, why = None, 'the replay is not faithful (exec vs self match differ): STOP'
    elif res['live']['lo'] > 0.5:
        mode, why = 'live', "live's consecutive-pair ranking lower bound > 50%"
    elif res['best']['lo'] > 0.5:
        mode, why = 'best', "live failed; best's lower bound > 50%"
    else:
        mode, why = None, 'live and best failed: STOP, the user defines (b) or switches the forecast off'
    print(f'  Q10 DECISION: forecast_mode = {mode} ({why}). Passing = some signal, not usefulness (Rule C).')
    return dict(forecast_mode=mode, why=why, K=K, results=res, attempts=n_att, sanity=dict(N=N, diff=d_pt, lo=dlo, hi=dhi))


if TEST:
    D = json.load(open(sys.argv[2]))
    for arm, cv in D['curves'].items():
        gate(attempts(cv, float(sys.argv[3]), float(sys.argv[4])), f'TEST (not a reading) arm {arm}: {sys.argv[2]}', 0)
else:
    cyc = sys.argv[1]
    K = int(json.load(open(BASE + f'analysis/c1_ik_K_{cyc}.json'))['K'])
    rho_hl = float(json.load(open(BASE + f'analysis/c1_order_constants_{cyc}.json'))['rho_fruit_per_h'])
    rho_sel = float(json.load(open(BASE + END[cyc] + '_meta.json'))['rho_fruit_per_h'])
    cv, paths = [], []
    for run, seeds in ((f'o1_cal_{cyc}', range(9000, 9060)), (f'o1_cal_{cyc}_x', range(9400, 9460))):
        path = re.findall(r'curves saved to (\S+)', open(BASE + f'supervise/{run}/job.log', errors='replace').read())[-1]
        D = json.load(open(path))
        m, ob = D['meta'], D['meta'].get('objective') or {}
        assert m.get('env_revision') == '6-R137', m.get('env_revision')
        assert ob.get('objective_revision') == 'C1' and ob.get('contact_weights') == dict(firm=0.30, wood=0.125, brush=0.025), ob
        assert 'pose_rule' not in m and m.get('low_level') == END[cyc], (m.get('pose_rule'), m.get('low_level'))
        oc = m.get('order_c1') or {}
        assert oc.get('forecast_mode') == 'live' and oc.get('forecast_log_version') == 2 and oc.get('forecast_k') == K, oc
        assert ('direct' in path) == (cyc == 'd'), path
        c = sorted(D['curves']['nearest'], key=lambda e: e['seed'])
        assert [e['seed'] for e in c] == list(seeds), (run, len(c))
        cv += c
        paths.append(path)
    out = gate(attempts(cv, rho_hl, rho_sel), f'== Q10 gate v2 [{"basket" if cyc == "b" else "direct"}] [camera] 6-R137 C1, '
               f'selector executing, o1_cal_{cyc} + _x nearest, 120 trees; rho_HL {rho_hl:.1f}, rho_sel {rho_sel:.1f}', K)
    json.dump(dict(out, cycle=cyc, curves=paths), open(BASE + f'analysis/c1_q10_gate_{cyc}.json', 'w'), indent=1, default=float)
