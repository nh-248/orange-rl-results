"""R111 selection-tree scoring [full knowledge], 6-R88. Usage: sel_score.py basket|direct
Selection trees 9200-9229 (fresh: not training 50000+, validation 9000-9059, test 9100-9189), greedy.
R111 rule: per seed, the headline model = the snapshot on the 1,000-decision grid with the highest fruit/h at
tau 30 s (ratio of sums). Save-best (learned<seed>) and the end model (final<seed>) are shown for reference,
not candidates. Nearest-first on the same trees is the reference. Noise check: the last-grid snapshot and the
final model have the SAME weights (checked below), so their difference is pure evaluation noise.
Paired percentile bootstrap over the 30 trees, 20,000 resamples."""
import json, sys, zipfile, hashlib, numpy as np
R = '/home/eue/agri_ws/experiment_results/env6-R88/'
cyc = sys.argv[1]
if cyc == 'basket':
    F = R + 'eval_v6_armsnearest-learned_sel/eval_curves_v6_armsnearest-learned_sel.json'; M = 'hier_v9if'
    V = [R + 'eval_v6/eval_curves_v6_seed0.json', R + 'eval_v6/eval_curves_v6.json']
else:
    F = R + 'eval_v6_direct_llv4d_ft_armsnearest-learned_sel/eval_curves_v6_direct_llv4d_ft_armsnearest-learned_sel.json'; M = 'hier_v9ifd'
    V = [R + 'eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft_seed0.json', R + 'eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft.json']
C = json.load(open(F))['curves']
B = 20000; rng = np.random.default_rng(0); idx = rng.integers(0, 30, (B, 30))
def arr(Cx, a):
    cv = sorted(Cx[a], key=lambda e: e['seed'])
    return np.array([e['seed'] for e in cv]), np.array([e['outcomes']['picked'] for e in cv], float), np.array([e['ep_time'] for e in cv], float)
fph = lambda p, t: p.sum() * 3600 / (t.sum() + 30 * len(t))
s_ref = arr(C, 'nearest')[0]; assert (s_ref == np.arange(9200, 9230)).all(), s_ref
for a in C: assert (arr(C, a)[0] == s_ref).all(), a
def pair(Ca, a, Cb, b):
    _, pa, ta = arr(Ca, a); _, pb, tb = arr(Cb, b)
    v = np.array([fph(pa[i], ta[i]) - fph(pb[i], tb[i]) for i in idx]); return fph(pa, ta) - fph(pb, tb), *np.percentile(v, [2.5, 97.5])
rate = lambda a: (lambda _, p, t: p * 3600 / (t + 30))(*arr(C, a))
def wsha(f):   # hash of the policy weights inside an SB3 zip
    with zipfile.ZipFile(f) as z: return hashlib.sha256(z.read('policy.pth')).hexdigest()[:12]
print(f'== {cyc} [full knowledge], {M}, selection trees 9200-9229, tau 30 s')
print(f'nearest: {fph(*arr(C, "nearest")[1:]):.1f} fruit/h')
for sd in (0, 1):
    grid = sorted([a for a in C if a.startswith(f's{sd}@')], key=lambda a: int(a.split('@')[1]))
    print(f'-- seed {sd}: grid {[int(a.split("@")[1]) for a in grid]}')
    sc = {}
    for a in grid + [f'learned{sd}', f'final{sd}']:
        m, lo, hi = pair(C, a, C, 'nearest'); sc[a] = fph(*arr(C, a)[1:])
        print(f'   {a:10s} {sc[a]:6.1f}  - nearest {m:+6.1f} ({lo:+6.1f} to {hi:+6.1f})  left {sum(1 for e in C[a] if e.get("left"))}')
    win = max(grid, key=lambda a: sc[a])
    rk = sorted(grid, key=lambda a: -sc[a])
    print(f'   R111 WINNER seed {sd}: {win} ({sc[win]:.1f}); runner-up {rk[1]} ({sc[rk[1]]:.1f}), gap {sc[win] - sc[rk[1]]:+.1f}')
    m, lo, hi = pair(C, win, C, f'final{sd}'); print(f'   winner - end model {m:+.1f} ({lo:+.1f} to {hi:+.1f})')
    last = grid[-1]; step = int(last.split('@')[1])
    h1 = wsha(R + f'{M}_snap_seed{sd}_step{step}.zip'); h2 = wsha(R + f'{M}_final_seed{sd}.zip')
    d = rate(last) - rate(f'final{sd}'); m, lo, hi = pair(C, last, C, f'final{sd}')
    print(f'   noise: {last} vs final{sd}, weights {"IDENTICAL" if h1 == h2 else "DIFFER"} ({h1} / {h2}): '
          f'{m:+.1f} ({lo:+.1f} to {hi:+.1f}); per-tree SD of the difference {d.std(ddof=1):.1f}, trees differing {np.sum(np.abs(d) > 1e-9)}/30')
    # validation trees: which of these models were evaluated there?
    Cv = json.load(open(V[sd]))['curves']; key = f's{sd}@{win.split("@")[1]}'
    print(f'   on VALIDATION (9000-9029): evaluated arms {sorted(a for a in Cv if a.endswith(str(sd)) or a.startswith(f"s{sd}@"))}; '
          f'winner {key} {"EVALUATED" if key in Cv else "NOT evaluated"}')
    for a in (key, f'learned{sd}', f'final{sd}', f's{sd}@2500'):
        if a in Cv:
            m, lo, hi = pair(Cv, a, Cv, 'nearest'); print(f'      val {a:10s} {fph(*arr(Cv, a)[1:]):6.1f} - nearest {m:+6.1f} ({lo:+6.1f} to {hi:+6.1f})')
