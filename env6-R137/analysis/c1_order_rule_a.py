"""RULE A: the camera ORDER LEARNER vs the heuristics, objective C1 (docs/READING_RULES_DRAFT.md §1; user decisions
2026-12-09 Q1-Q3; written by agri-ws-17 2026-12-11, FROZEN before any order-learner run exists; sha256 recorded in
ROBUSTNESS_PLAN). Per cycle ([basket], [direct]), [camera] 6-R137, objective C1, pose level SHORTEST (R149), the
forecast source per the Q10 gate (c1_q10_gate.py output).

RUN NAMES (supervise/<run>/job.log -> 'curves saved to'; all run_order_contact_eval.py, --pose-rule shortest, the C1
END selector as --low-level, the Q10 forecast mode):
  o1_cal_<c>   calibration: --arms nearest,lam1.0, trees 9000-9059 (FRESH comparators; also the Q10 data)
  o1_sel_<c>   selection: --selection-trees --trees 30 --arms learned --snapshots, trees 9200-9229 (R111)
  o1_val_<c>   validation: the selected snapshot (+ the END / best models), trees 9000-9059
MODE "select <c>" (Q1, AGREED): among the training snapshots s0@<step> on the 30 selection trees, the one with the
  highest MARKETABLE fruit/h (ratio of sums, tau 30; ties -> the earlier step) is "the learned order learner".
  Writes c1_order_selection_<c>.json. Run once, before o1_val_<c>.
MODE "read" (default): per cycle, learned = arm s0@<selected step> of o1_val_<c>; comparator = lam1.0 of o1_cal_<c>
  (Q2, AGREED: chosen in advance, re-run fresh); nearest-first (o1_cal) and the END model printed beside it.
METRICS (as c1_win_rule.py fc73335f): fruit/h, marketable fruit/h = (picks - K) * 3600 / sum(T + 30) with K the C1
  cost at the frozen weights, harvest fraction, guard G = (firm + primary-wood hits) per 100 picks. Paired percentile
  bootstrap over trees, 20,000, seed 0, 95%.
WIN per cycle, ALL of (Q3, AGREED: the pose rule's thresholds): 1. marketable CI lower bound > 0; 2. fruit/h point
  difference >= -10; 3. harvest point difference >= -5 points; 4. G point difference <= +5. Each cycle its own verdict.
GATES (abort, no verdict): META env 6-R137, objective C1 frozen weights, motion log >= 2, pose_rule shortest,
  META order_c1.forecast_mode = the Q10 decision of that cycle (c1_q10_gate_<c>.json), seeds exactly 9000-9059 /
  9200-9229, per-tree n_reach identical across arms, percept contact_cost = the recomputed K (1e-9).
  MODEL = TRAINING (agri-ws-54 review): o1_sel / o1_val META order_c1.models = hier_v9if[d]pt_cnt_fc<mode>_contact, and
  its training sidecar <models>_c1_meta.json has forecast_mode = the Q10 mode, network SetDQNPolicyCount, objective
  average_reward, rho 124.8 (basket) / 156.6 (direct). Snapshot arms s<seed>@<step>, one seed per run.
NOTE: lam1.0 was chosen as the best rule on these same trees (R146 / R147), so even re-run fresh its estimate leans
  optimistic: conservative against the learner.
--dry-run learned=<run>:<arm> comparator=<run>:<arm> [cycle=b|d]: the pipeline on other records; no verdict.
Usage: c1_order_rule_a.py select b|d    |    c1_order_rule_a.py    |    c1_order_rule_a.py --dry-run ..."""
import json
import os
import re
import sys

import numpy as np
from orange_rl import contact_aware as CA

BASE = '/home/eue/agri_ws/experiment_results/env6-R137/'
AN = BASE + 'analysis/'
VAL, SEL = list(range(9000, 9060)), list(range(9200, 9230))
TAU, X, Y, Z, B, CONF = 30.0, 10.0, 0.05, 5.0, 20000, 0.95
FROZEN_W = dict(firm=0.30, wood=0.125, brush=0.025)
CYCLE = dict(b='[basket]', d='[direct]')
DRY = '--dry-run' in sys.argv
TAG = 'DRY RUN (no verdict) | ' if DRY else ''
assert CA.CONTACT_WEIGHTS == FROZEN_W and CA.OBJECTIVE_REVISION == 'C1'


def curves_file(run):
    log = BASE + f'supervise/{run}/job.log'
    if not os.path.exists(log):
        return None
    saved = re.findall(r'curves saved to (\S+)', open(log, errors='replace').read())
    return saved[-1] if saved else None


def primary_wood_hits(pc):
    return sum(1 for x in (pc.get('wood_contact_log') or [])
               if x.get('where') in ('approach', 'envelope') and set(x.get('kinds') or []) & {0, 1})


def load(run, arm, seeds, cyc, mode=None):
    path = curves_file(run)
    if path is None:
        return None
    D = json.load(open(path))
    meta = D.get('meta') or {}
    if not DRY:
        assert meta.get('env_revision') == '6-R137', (run, meta.get('env_revision'))
        ob = meta.get('objective') or {}
        assert ob.get('objective_revision') == 'C1' and ob.get('contact_weights') == FROZEN_W, (run, ob)
        assert int(ob.get('motion_log_version', 1)) >= 2, (run, 'motion log v1')
        assert meta.get('pose_rule') == 'shortest', (run, meta.get('pose_rule'))
        if mode is not None:
            assert (meta.get('order_c1') or {}).get('forecast_mode') == mode, (run, meta.get('order_c1'), mode)
        assert ('direct' in path) == (cyc == 'd'), (run, path)
    if arm not in D['curves']:
        return None
    c = sorted(D['curves'][arm], key=lambda e: e['seed'])
    assert [e['seed'] for e in c] == seeds, (run, arm, [e['seed'] for e in c][:5], len(c))
    rows = []
    for e in c:
        pc = e['percept']
        k = CA.contact_cost(CA.contact_events(pc))
        if not DRY:
            assert abs(k - float(pc['contact_cost'])) < 1e-9, (run, e['seed'], k, pc['contact_cost'])
        rows.append((float(e['outcomes']['picked']), k, float(e['ep_time']) + TAU, float(e['n_reach']),
                     float(CA.contact_events(pc)[0] + primary_wood_hits(pc))))
    return np.array(rows), c, D


def stats(a, idx=None):
    s = (a if idx is None else a[idx]).sum(axis=0)
    p, k, t, r, g = s
    return np.array([p * 3600 / t, (p - k) * 3600 / t, p / r, 100.0 * g / p])


def paired(a, b):
    idx = np.random.default_rng(0).integers(0, len(a), size=(B, len(a)))
    d = np.array([stats(a, i) - stats(b, i) for i in idx])
    lo, hi = np.percentile(d, [100 * (1 - CONF) / 2, 100 * (1 + CONF) / 2], axis=0)
    return stats(a) - stats(b), lo, hi


EXPECT_RHO = dict(b=124.8, d=156.6)


def check_model(run, D, cyc, mode):
    """The evaluated learned models are the trained ones (prefix + the training sidecar)."""
    models = ((D.get('meta') or {}).get('order_c1') or {}).get('models')
    want = 'hier_v9if' + ('d' if cyc == 'd' else '') + 'pt_cnt_fc' + mode + '_contact'
    if DRY:
        return
    assert models == want, (run, models, want)
    m = json.load(open(BASE + f'{models}_c1_meta.json'))
    assert m['forecast_mode'] == mode and m['network'] == 'SetDQNPolicyCount', (run, m)
    assert m['objective_kind'] == 'average_reward' and m['gamma_per_10s'] is None, (run, m)
    assert m['rho_fruit_per_h'] == EXPECT_RHO[cyc], (run, m)


def q10_mode(cyc):
    f = AN + f'c1_q10_gate_{cyc}.json'
    if not os.path.exists(f):
        raise SystemExit(f'NO VERDICT: {f} missing (the Q10 gate decides the forecast mode first)')
    m = json.load(open(f)).get('forecast_mode')
    if m not in ('rule', 'best', 'off'):
        raise SystemExit(f'NO VERDICT: Q10 gate for {cyc} gives no forecast mode ({m}); the user decides')
    return m


def select(cyc):
    mode = q10_mode(cyc)
    path = curves_file(f'o1_sel_{cyc}')
    if path is None:
        raise SystemExit(f'o1_sel_{cyc}: no curves')
    D = json.load(open(path))
    check_model(f'o1_sel_{cyc}', D, cyc, mode)
    snaps = sorted((int(a.split('@')[1]), a) for a in D['curves'] if re.match(r'^s\d+@\d+$', a))
    assert len({a.split('@')[0] for _, a in snaps}) == 1, ('one seed per selection run', [a for _, a in snaps])
    res = []
    for step, arm in snaps:
        a, _c, _D = load(f'o1_sel_{cyc}', arm, SEL, cyc, mode)
        res.append((step, arm, *stats(a)))
    for step, arm, f, m, h, g in res:
        print(f'  {CYCLE[cyc]} {arm:10s} (decision {step}): fruit/h {f:6.1f}  marketable {m:6.1f}  harvest {100 * h:5.1f}%  G {g:5.1f}')
    best = max(res, key=lambda r: (r[3], -r[0]))
    out = dict(cycle=cyc, selected_arm=best[1], selected_step=best[0], marketable=best[3], forecast_mode=mode,
               rule='highest marketable fruit/h on trees 9200-9229 (Q1); ties -> earlier step')
    json.dump(out, open(AN + f'c1_order_selection_{cyc}.json', 'w'), indent=1)
    print(f'  SELECTED {CYCLE[cyc]}: {best[1]} (marketable {best[3]:.1f}) -> c1_order_selection_{cyc}.json')


def read(cyc, learned, comp, extra):
    print(f'== {TAG}{CYCLE[cyc]} [camera] 6-R137, objective C1, shortest poses: RULE A (order learner vs lam1.0)')
    L, Cm = learned, comp
    if L is None or Cm is None:
        print(f'  {TAG}NO VERDICT: learned or comparator missing')
        return
    same = [e['n_reach'] for e in L[1]] == [e['n_reach'] for e in Cm[1]]
    print(f'  {TAG}n_reach per tree identical: {same}')
    if not same and not DRY:
        print('  NO VERDICT: n_reach differs (census not shared)')
        return
    for name, X_ in [('learned', L), ('lam1.0', Cm)] + extra:
        f, m, h, g = stats(X_[0])
        print(f'  {TAG}{name:14s} fruit/h {f:6.1f}  marketable {m:6.1f}  harvest {100 * h:5.1f}%  G {g:5.1f}  picks {int(X_[0][:, 0].sum())}')
    d, lo, hi = paired(L[0], Cm[0])
    print(f'  {TAG}learned - lam1.0 (DECIDES): marketable {d[1]:+6.1f} [{lo[1]:+6.1f}, {hi[1]:+6.1f}]  fruit/h {d[0]:+6.1f} '
          f'[{lo[0]:+6.1f}, {hi[0]:+6.1f}]  harvest {100 * d[2]:+5.1f} pts [{100 * lo[2]:+5.1f}, {100 * hi[2]:+5.1f}]  '
          f'G {d[3]:+5.1f} [{lo[3]:+5.1f}, {hi[3]:+5.1f}]')
    c1, p2, p3, p4 = lo[1] > 0.0, d[0] >= -X, d[2] >= -Y, d[3] <= Z
    print(f'  {TAG}criteria: 1 marketable CI > 0: {c1}; 2 fruit/h >= -{X:g}: {p2}; 3 harvest >= -{100 * Y:g} pts: {p3}; '
          f'4 G <= +{Z:g}: {p4}')
    for name, X_ in extra:
        d2, lo2, hi2 = paired(L[0], X_[0])
        print(f'  {TAG}learned - {name} (descriptive): marketable {d2[1]:+6.1f} [{lo2[1]:+6.1f}, {hi2[1]:+6.1f}]  fruit/h {d2[0]:+6.1f}')
    if not DRY:
        print(f'  VERDICT {CYCLE[cyc]}: the order learner {"WINS" if (c1 and p2 and p3 and p4) else "does NOT win"} '
              f'against lam1.0 (chosen in advance)')


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'select':
        select(sys.argv[2])
    elif DRY:
        kv = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x)
        cyc = kv.get('cycle', 'b')
        lr, la = kv['learned'].split(':')
        cr, ca = kv['comparator'].split(':')
        read(cyc, load(lr, la, VAL, cyc), load(cr, ca, VAL, cyc), [])
    else:
        for cyc in ('b', 'd'):
            mode = q10_mode(cyc)
            sel = json.load(open(AN + f'c1_order_selection_{cyc}.json'))
            assert sel['forecast_mode'] == mode, (sel, mode)
            L = load(f'o1_val_{cyc}', sel['selected_arm'], VAL, cyc, mode)
            if L is not None:
                check_model(f'o1_val_{cyc}', L[2], cyc, mode)
            C = load(f'o1_cal_{cyc}', 'lam1.0', VAL, cyc)
            extra = [(n, x) for n, x in (('nearest', load(f'o1_cal_{cyc}', 'nearest', VAL, cyc)),
                                         ('END model', load(f'o1_val_{cyc}', 'final0', VAL, cyc, mode)))
                     if x is not None]
            read(cyc, L, C, extra)
