"""RULE A v2: the camera ORDER LEARNER vs the heuristics, objective C1 (docs/READING_RULES_DRAFT.md §1; user decisions
2026-12-09 Q1-Q3 and 2026-12-11: 120 trees, sequential seeds, the harvest principle, the pose level = the C1 selector
(ledger R150); agri-ws-17 2026-12-12, RE-FROZEN before any order-learner data, replacing v1 5bc040dd; sha256 in
ROBUSTNESS_PLAN). Per cycle (fruit to fruit first; the basket at the very end), [camera] 6-R137, objective C1.

RUNS (supervise/<run>/job.log -> 'curves saved to'; all run_order_contact_eval.py, the C1 selector executing, its END
model as --low-level, --forecast <Q10 mode> --forecast-k K):
  o1_cal_<c>, o1_cal_<c>_x   calibration, --arms nearest,lam1.0, trees 9000-9059 / 9400-9459 (FRESH comparators)
  o1_sel_<c>                 selection, --selection-trees --trees 30 --arms nearest,learned --snapshots (R111)
  o1_val_<c>, o1_val_<c>_x   validation, the selected snapshot (+ best / END models), trees 9000-9059 / 9400-9459
  seed 1 (sequential rule): o1_sel_s1_<c>, o1_val_s1_<c>, o1_val_s1_<c>_x
MODE "select <c> [--seed1]" (Q1): the snapshot s<seed>@<step> with the highest MARKETABLE fruit/h on the 30 selection
  trees 9200-9229 (ties -> the earlier step) is "the learned order learner". Writes c1_order_selection[_s1]_<c>.json.
MODE "read <c>" (seed 0) and "claim <c>" (after seed 1):
  learned = the selected snapshot on 120 trees; comparator = lam1.0 (Q2, chosen in advance, re-run fresh).
METRICS (as c1_win_rule.py fc73335f), pooled over the 120 trees, tau 30 s: fruit/h; marketable = (picks - K) * 3600 /
  sum(T + 30); harvest = picks / n_reach; guard G = (firm + primary-wood hits) per 100 picks. Paired percentile
  bootstrap over trees, 20,000, seed 0, 95%. MDE80 = 2.8 x the bootstrap SE of the marketable difference, printed.
HEADLINE WIN (seed 0), ALL of: 1. marketable CI lower bound > 0; 2. fruit/h point difference >= -10; 4. G point
  difference <= +5. Criterion 3 (harvest >= -5 points) is NOT in the headline (user 2026-12-11: "I want the learner to
  know when to drop the guard rather than spoon-feeding it this awareness"); the OLD reading with it is printed as
  SECONDARY. Harvest is always reported (learned - lam1.0 in points, 95% CI).
SEQUENTIAL SEEDS (user 2026-12-11): a seed-0 headline win reads "WIN ON SEED 0, PENDING seed-1 replication" and is NOT
  yet a win. "claim": seed 1's marketable difference has the same sign AND the pooled two-seed difference (both seeds'
  trees, paired by tree) has its 95% CI lower bound > 0 AND, pooled, fruit/h >= -10 and G <= +5 -> "WIN, replicated". A seed-0 tie / loss is reported with the
  MDE and "one training seed"; seed 1 is then optional.
ABANDONMENT-COST SENSITIVITY (descriptive): marketable_c = (sum picks - sum K - c * sum max(n_reach - picks, 0)) * 3600 /
  sum(T + 30); learned - lam1.0 at c = 0.1, 0.25, 0.5, 1.0 fruit per left-behind fruit (paired bootstrap), and the
  break-even c* where the point difference crosses 0, printed WITH its direction (the lead vanishes / the learner
  leads for c > c*; "no flip in c >= 0" when the signs differ).
DESCRIPTIVE: nearest-first and the END model beside the learned; per level, the selector's dropped attempts per 100
  attempts and the order learner's LEAVE decisions per tree (two levels can drop fruit, R150 condition 5); the
  distribution-shift check (R150 condition 4): the selector's per-attempt outcome rates under the learned order vs under
  nearest-first. lam1.0 was chosen on 9000-9059 (R146 / R147): its estimate there leans optimistic, conservative against
  the learner.
GATES (abort, no verdict): META env 6-R137, objective C1 frozen weights, motion log >= 2, NO pose_rule and low_level =
  the cycle's C1 END (the selector executes), order_c1 forecast_mode = the Q10 mode and forecast_k = K
  (c1_q10_gate_<c>.json), seeds exactly 9000-9059 / 9400-9459 / 9200-9229, n_reach identical across arms, cost
  recomputed (1e-9); MODEL = TRAINING: META models = hier_v9if[d]pt_cnt_fc<mode>_k<K>_plsel_contact and its sidecar
  (forecast_mode, forecast_k, pose_level selector, network SetDQNPolicyCount, average reward, rho = the constants file's).
--dry-run learned=<run>:<arm> comparator=<run>:<arm> [cycle=b|d]: the pipeline on other (60-tree) records; no verdict.
Usage: c1_order_rule_a.py select d [--seed1]  |  c1_order_rule_a.py read d  |  c1_order_rule_a.py claim d  |  --dry-run"""
import json
import os
import re
import sys

import numpy as np
from orange_rl import contact_aware as CA

BASE = '/home/eue/agri_ws/experiment_results/env6-R137/'
AN = BASE + 'analysis/'
END = dict(b='lowlevel_v4pt_contact_lambda0.0_seed0_final', d='lowlevel_v4dpt_contact_lambda0.0_seed0_final')
VAL, XTR, SEL = list(range(9000, 9060)), list(range(9400, 9460)), list(range(9200, 9230))
TAU, X, Y, Z, B, CONF = 30.0, 10.0, 0.05, 5.0, 20000, 0.95
CS = (0.1, 0.25, 0.5, 1.0)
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


def q10(cyc):
    g = json.load(open(AN + f'c1_q10_gate_{cyc}.json'))
    if g.get('forecast_mode') not in ('live', 'best'):
        raise SystemExit(f'NO VERDICT: the Q10 gate gives no forecast mode for {cyc}')
    return g['forecast_mode'], int(g['K'])


def prefix(cyc, mode, K):
    return 'hier_v9if' + ('d' if cyc == 'd' else '') + f'pt_cnt_fc{mode}_k{K}_plsel_contact'


def check_meta(run, D, cyc, learned):
    m = D.get('meta') or {}
    if DRY:
        return
    ob = m.get('objective') or {}
    assert m.get('env_revision') == '6-R137', (run, m.get('env_revision'))
    assert ob.get('objective_revision') == 'C1' and ob.get('contact_weights') == FROZEN_W, (run, ob)
    assert int(ob.get('motion_log_version', 1)) >= 2, (run, 'motion log v1')
    assert 'pose_rule' not in m and m.get('low_level') == END[cyc], (run, m.get('pose_rule'), m.get('low_level'))
    mode, K = q10(cyc)
    oc = m.get('order_c1') or {}
    assert oc.get('forecast_mode') == mode and oc.get('forecast_k') == K, (run, oc, mode, K)
    assert ('direct' in curves_file(run)) == (cyc == 'd'), run
    if learned:
        want = prefix(cyc, mode, K)
        assert oc.get('models') == want, (run, oc.get('models'), want)
        s = json.load(open(BASE + f'{want}_c1_meta.json'))
        const = json.load(open(AN + f'c1_order_constants_{cyc}.json'))
        assert s['forecast_mode'] == mode and int(s['forecast_k']) == K and s['pose_level'] == 'selector', (run, s)
        assert s['network'] == 'SetDQNPolicyCount' and s['objective_kind'] == 'average_reward', (run, s)
        assert abs(float(s['rho_fruit_per_h']) - float(const['rho_fruit_per_h'])) < 1e-9, (run, s, const)


def primary_wood_hits(pc):
    return sum(1 for x in (pc.get('wood_contact_log') or [])
               if x.get('where') in ('approach', 'envelope') and set(x.get('kinds') or []) & {0, 1})


def rows_of(c):
    out = []
    for e in c:
        pc = e['percept']
        k = CA.contact_cost(CA.contact_events(pc))
        if not DRY:
            assert abs(k - float(pc['contact_cost'])) < 1e-9, (e['seed'], k)
        p, r = float(e['outcomes']['picked']), float(e['n_reach'])
        out.append((p, k, float(e['ep_time']) + TAU, r, float(CA.contact_events(pc)[0] + primary_wood_hits(pc)),
                    max(r - p, 0.0)))
    return out


def load(runs_seeds, arm, cyc, learned=False):
    rows, cs = [], []
    for run, seeds in runs_seeds:
        p = curves_file(run)
        if p is None:
            return None
        D = json.load(open(p))
        check_meta(run, D, cyc, learned)
        if arm not in D['curves']:
            return None
        c = sorted(D['curves'][arm], key=lambda e: e['seed'])
        assert [e['seed'] for e in c] == seeds, (run, arm, len(c))
        rows += rows_of(c)
        cs += c
    return np.array(rows), cs


def stats(a, idx=None, c=0.0):
    p, k, t, r, g, left = (a if idx is None else a[idx]).sum(axis=0)
    return np.array([p * 3600 / t, (p - k) * 3600 / t, p / r, 100.0 * g / p, (p - k - c * left) * 3600 / t])


def paired(a, b, c=0.0):
    idx = np.random.default_rng(0).integers(0, len(a), size=(B, len(a)))
    d = np.array([stats(a, i, c) - stats(b, i, c) for i in idx])
    lo, hi = np.percentile(d, [100 * (1 - CONF) / 2, 100 * (1 + CONF) / 2], axis=0)
    return stats(a, None, c) - stats(b, None, c), lo, hi, d[:, 1].std()


def level_rates(cs):
    att = sum(sum(e['outcomes'].get(k, 0) for k in ('picked', 'plan_fail', 'contact', 'dropped')) for e in cs)
    drop = sum(e['outcomes'].get('dropped', 0) for e in cs)
    leaves = sum(sum(1 for r in (e.get('percept') or {}).get('forecast_log') or [] if r.get('chosen') == 'leave') for e in cs)
    rates = {k: sum(e['outcomes'].get(k, 0) for e in cs) / max(att, 1) for k in ('picked', 'plan_fail', 'contact', 'dropped')}
    return 100.0 * drop / max(att, 1), leaves / max(len(cs), 1), rates


def read(cyc, L, C, extra, seed_label='seed 0'):
    print(f'== {TAG}{CYCLE[cyc]} [camera] 6-R137, C1, the C1 selector executing: RULE A v2 (order learner vs lam1.0), '
          f'{seed_label}, {len(L[0]) if L else 0} trees')
    if L is None or C is None:
        print(f'  {TAG}NO VERDICT: learned or comparator missing')
        return None
    same = [e['n_reach'] for e in L[1]] == [e['n_reach'] for e in C[1]]
    if not same and not DRY:
        print('  NO VERDICT: n_reach differs (census not shared)')
        return None
    for name, X_ in [('learned', L), ('lam1.0', C)] + extra:
        f, m, h, g, _ = stats(X_[0])
        dr, lv, _r = level_rates(X_[1])
        print(f'  {TAG}{name:10s} fruit/h {f:6.1f}  marketable {m:6.1f}  harvest {100 * h:5.1f}%  G {g:5.1f}  '
              f'selector drops {dr:4.1f} per 100 attempts  order LEAVEs {lv:.2f} per tree')
    d, lo, hi, se = paired(L[0], C[0])
    print(f'  {TAG}learned - lam1.0: marketable {d[1]:+6.1f} [{lo[1]:+6.1f}, {hi[1]:+6.1f}] (MDE80 {2.8 * se:.1f})  '
          f'fruit/h {d[0]:+6.1f} [{lo[0]:+6.1f}, {hi[0]:+6.1f}]  HARVEST {100 * d[2]:+5.1f} pts [{100 * lo[2]:+5.1f}, '
          f'{100 * hi[2]:+5.1f}]  G {d[3]:+5.1f} [{lo[3]:+5.1f}, {hi[3]:+5.1f}]')
    c1, p2, p3, p4 = lo[1] > 0.0, d[0] >= -X, d[2] >= -Y, d[3] <= Z
    head = c1 and p2 and p4
    print(f'  {TAG}HEADLINE criteria: 1 marketable CI > 0: {c1}; 2 fruit/h >= -{X:g}: {p2}; 4 G <= +{Z:g}: {p4}')
    print(f'  {TAG}SECONDARY (old reading, + criterion 3 harvest >= -{100 * Y:g} pts: {p3}): '
          f'{"would win" if head and p3 else "would not win"}')
    l_rate = lambda a: a[:, 5].sum() * 3600 / a[:, 2].sum()
    slope = l_rate(L[0]) - l_rate(C[0])
    for c in CS:
        dc, loc, hic, _ = paired(L[0], C[0], c)
        print(f'  {TAG}abandonment cost c = {c:4.2f}: marketable_c difference {dc[4]:+6.1f} [{loc[4]:+6.1f}, {hic[4]:+6.1f}]')
    print(f'  {TAG}{cstar_text(d[1], slope)}')
    for name, X_ in extra:
        d2, lo2, hi2, _ = paired(L[0], X_[0])
        print(f'  {TAG}learned - {name} (descriptive): marketable {d2[1]:+6.1f} [{lo2[1]:+6.1f}, {hi2[1]:+6.1f}]  fruit/h {d2[0]:+6.1f}')
    ex = dict(extra)
    if 'nearest' in ex:
        rl, rn = level_rates(L[1])[2], level_rates(ex['nearest'][1])[2]
        print(f'  {TAG}distribution shift (selector per-attempt rates, learned order vs nearest-first): '
              + ', '.join(f'{k} {100 * rl[k]:.1f}% vs {100 * rn[k]:.1f}%' for k in rl))
    if not DRY:
        print(f'  VERDICT {CYCLE[cyc]} ({seed_label}): ' + ('WIN ON SEED 0, PENDING seed-1 replication (not yet a win)'
                                                          if head else f'does NOT win (one training seed; MDE80 {2.8 * se:.1f})'))
    return dict(head=head, d=d, lo=lo, hi=hi)


def cstar_text(d, slope):
    """The break-even abandonment cost WITH its direction (agri-ws-54): marketable_c difference = d - c * slope."""
    if slope == 0 or d == 0 or np.sign(d) != np.sign(slope):
        return f'break-even c*: no flip in c >= 0 (difference {d:+.1f}, left-behind rate difference {slope:+.2f} per h)'
    c = d / slope
    where = 'in [0, 1]' if c <= 1 else 'beyond 1 fruit per left-behind fruit'
    if d > 0:
        return f"break-even c* = {c:.2f} ({where}): the learner's lead VANISHES for c > c*"
    return f'break-even c* = {c:.2f} ({where}): the learner LEADS for c > c*'


def select(cyc, s1):
    mode, K = q10(cyc)
    run = f'o1_sel_{"s1_" if s1 else ""}{cyc}'
    D = json.load(open(curves_file(run)))
    check_meta(run, D, cyc, True)
    arms = sorted((a for a in D['curves'] if re.match(r'^s\d+@\d+$', a)), key=lambda a: int(a.split('@')[1]))
    assert len({a.split('@')[0] for a in arms}) == 1, ('one seed per selection run', arms)
    res = []
    for arm in arms:
        c = sorted(D['curves'][arm], key=lambda e: e['seed'])
        assert [e['seed'] for e in c] == SEL, (arm, len(c))
        res.append((int(arm.split('@')[1]), arm, stats(np.array(rows_of(c)))[1]))
        print(f'  {CYCLE[cyc]} {arm}: marketable {res[-1][2]:.1f} on the selection trees')
    best = max(res, key=lambda r: (r[2], -r[0]))
    out = dict(cycle=cyc, seed=(1 if s1 else 0), selected_arm=best[1], selected_step=best[0], marketable=best[2],
               forecast_mode=mode, K=K, rule='highest marketable fruit/h on trees 9200-9229 (Q1); ties -> earlier step')
    json.dump(out, open(AN + f'c1_order_selection{"_s1" if s1 else ""}_{cyc}.json', 'w'), indent=1)
    print(f'  SELECTED {CYCLE[cyc]} seed {1 if s1 else 0}: {best[1]} (marketable {best[2]:.1f})')


def learned_of(cyc, s1):
    sel = json.load(open(AN + f'c1_order_selection{"_s1" if s1 else ""}_{cyc}.json'))
    v = f'o1_val_{"s1_" if s1 else ""}{cyc}'
    return load([(v, VAL), (v + '_x', XTR)], sel['selected_arm'], cyc, True)


if __name__ == '__main__':
    if DRY:
        kv = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x)
        cyc = kv.get('cycle', 'd')
        lr, la = kv['learned'].split(':')
        cr, ca = kv['comparator'].split(':')
        read(cyc, load([(lr, VAL)], la, cyc), load([(cr, VAL)], ca, cyc), [('nearest', load([(cr, VAL)], ca, cyc))])
    elif sys.argv[1] == 'select':
        select(sys.argv[2], '--seed1' in sys.argv)
    else:
        what, cyc = sys.argv[1], sys.argv[2]
        cal = [(f'o1_cal_{cyc}', VAL), (f'o1_cal_{cyc}_x', XTR)]
        C = load(cal, 'lam1.0', cyc)
        if what == 'read':
            L = learned_of(cyc, False)
            extra = [(n, x) for n, x in (('nearest', load(cal, 'nearest', cyc)),
                                         ('END model', load([(f'o1_val_{cyc}', VAL), (f'o1_val_{cyc}_x', XTR)], 'final0', cyc, True)))
                     if x is not None]
            read(cyc, L, C, extra)
        elif what == 'claim':
            L0, L1 = learned_of(cyc, False), learned_of(cyc, True)
            r1 = read(cyc, L1, C, [], 'seed 1')
            d0 = stats(L0[0])[1] - stats(C[0])[1]
            A, Bm = np.vstack([L0[0], L1[0]]), np.vstack([C[0], C[0]])
            n = len(L0[0])
            idx = np.random.default_rng(0).integers(0, n, (B, n))
            bs = np.array([stats(A, np.hstack([i, i + n]))[1] - stats(Bm, np.hstack([i, i + n]))[1] for i in idx])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            pooled = stats(A) - stats(Bm)                  # headline criteria 2 and 4 on the pooled seeds (agri-ws-54)
            p2, p4 = pooled[0] >= -X, pooled[3] <= Z
            ok = r1 is not None and np.sign(d0) == np.sign(r1['d'][1]) and lo > 0 and p2 and p4
            print(f'== CLAIM {CYCLE[cyc]}: seed 0 {d0:+.1f}, seed 1 {r1["d"][1] if r1 else float("nan"):+.1f}, pooled CI '
                  f'[{lo:+.1f}, {hi:+.1f}]; pooled fruit/h {pooled[0]:+.1f} (>= -{X:g}: {p2}), pooled G {pooled[3]:+.1f} '
                  f'(<= +{Z:g}: {p4}) -> {"WIN, replicated over two training seeds" if ok else "NOT replicated: not a win"}')
