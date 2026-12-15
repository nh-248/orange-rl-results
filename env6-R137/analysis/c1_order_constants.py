"""THE ORDER LEARNER'S rho AND TIME CAP from the fresh calibration run (ledger R150 condition 2; agri-ws-17 2026-12-11,
FROZEN before the calibration run exists; sha256 in ROBUSTNESS_PLAN).
- rho = lam1.0's MARKETABLE fruit/h on all 120 trees (9000-9059 + 9400-9459), under the SAME pose level the learner will
  use: the C1 selector (runs o1_cal_<c> + o1_cal_<c>_x) or, for the shortest ablation, shortest (o1_calshort_<c> +
  o1_calshort_<c>_x -> the _short file).
  marketable = (sum picks - sum K) * 3600 / sum(T + 30), K = the C1 contact cost per tree (frozen weights).
  rho is a TRAINING PARAMETER (the opportunity cost of time in 10 * (picks - cost - rho * dt)), NOT a claim: lam1.0 stays
  Rule A's comparator (Q2, chosen in advance) even if another rule edges it by point estimate under this pose level.
- time cap = 2 x nearest-first's longest episode on trees 9000-9029 (the R51 recipe), rounded to whole seconds: a safety
  cap that never binds a sensible policy (a time-out, bootstraps).
GATES: META env 6-R137, objective C1 frozen weights, the pose level as named (no pose_rule = the selector, with low_level
  = the cycle's C1 END model; pose_rule shortest for _short), seeds exactly 9000-9059 / 9400-9459, cost recomputed (1e-9).
Writes c1_order_constants_<c>[_short].json (read by train_order_contact.py) with the inputs' paths and sha256.
Usage: c1_order_constants.py d|b [--short]"""
import hashlib
import json
import os
import re
import sys

from orange_rl import contact_aware as CA

BASE = '/home/eue/agri_ws/experiment_results/env6-R137/'
END = dict(b='lowlevel_v4pt_contact_lambda0.0_seed0_final', d='lowlevel_v4dpt_contact_lambda0.0_seed0_final')
TAU = 30.0
FROZEN_W = dict(firm=0.30, wood=0.125, brush=0.025)
assert CA.CONTACT_WEIGHTS == FROZEN_W


def curves(run, cyc, short, seeds):
    log = open(BASE + f'supervise/{run}/job.log', errors='replace').read()
    path = re.findall(r'curves saved to (\S+)', log)[-1]
    D = json.load(open(path))
    m = D['meta']
    ob = m.get('objective') or {}
    assert m.get('env_revision') == '6-R137', (run, m.get('env_revision'))
    assert ob.get('objective_revision') == 'C1' and ob.get('contact_weights') == FROZEN_W, (run, ob)
    assert m.get('low_level') == END[cyc], (run, m.get('low_level'))
    assert (m.get('pose_rule') == 'shortest') if short else ('pose_rule' not in m), (run, m.get('pose_rule'))
    assert ('direct' in path) == (cyc == 'd'), (run, path)
    out = {}
    for arm in ('nearest', 'lam1.0'):
        c = sorted(D['curves'][arm], key=lambda e: e['seed'])
        assert [e['seed'] for e in c] == seeds, (run, arm, len(c))
        for e in c:
            k = CA.contact_cost(CA.contact_events(e['percept']))
            assert abs(k - float(e['percept']['contact_cost'])) < 1e-9, (run, e['seed'])
        out[arm] = c
    return path, out


if __name__ == '__main__':
    cyc, short = sys.argv[1], '--short' in sys.argv
    tag = 'calshort' if short else 'cal'
    pa, A = curves(f'o1_{tag}_{cyc}', cyc, short, list(range(9000, 9060)))
    pb, Bx = curves(f'o1_{tag}_{cyc}_x', cyc, short, list(range(9400, 9460)))
    lam = A['lam1.0'] + Bx['lam1.0']
    p = sum(float(e['outcomes']['picked']) for e in lam)
    k = sum(CA.contact_cost(CA.contact_events(e['percept'])) for e in lam)
    t = sum(float(e['ep_time']) + TAU for e in lam)
    rho = (p - k) * 3600.0 / t
    near = [e for e in A['nearest'] if 9000 <= e['seed'] <= 9029]
    longest = max(float(e['ep_time']) for e in near)
    cap = int(round(2.0 * longest))
    out = dict(cycle=cyc, pose_level=('shortest' if short else 'selector'), rho_fruit_per_h=round(rho, 3),
               rho_is="lam1.0's marketable fruit/h on 120 trees under this pose level (a training parameter, not a claim)",
               time_cap_s=cap, longest_nearest_episode_9000_9029_s=round(longest, 2),
               inputs={pa: hashlib.sha256(open(pa, 'rb').read()).hexdigest(),
                       pb: hashlib.sha256(open(pb, 'rb').read()).hexdigest()},
               script_sha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
    f = BASE + f'analysis/c1_order_constants_{cyc}{"_short" if short else ""}.json'
    json.dump(out, open(f, 'w'), indent=1)
    print(f'[{cyc}{" short" if short else ""}] rho {rho:.1f} marketable fruit/h (lam1.0, 120 trees), cap {cap} s '
          f'(2 x {longest:.1f} s) -> {f}')
