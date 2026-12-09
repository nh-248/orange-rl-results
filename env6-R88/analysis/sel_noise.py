"""R116/R117 add-on: is the spread of snapshot scores on the selection trees larger than evaluation noise?
Noise per model = SD of (last-grid snapshot - final model) over 20,000 tree bootstraps / sqrt(2)
(the two differ by one update, 2-5% of choices: an upper bound on pure noise). Compared with the SD of the
grid snapshots' fruit/h, and the expected winner's lead from noise alone (max of K draws - their mean)."""
import json, numpy as np
R = '/home/eue/agri_ws/experiment_results/env6-R88/'
fph = lambda p, t: p.sum() * 3600 / (t.sum() + 30 * len(t))
rng = np.random.default_rng(0); idx = rng.integers(0, 30, (20000, 30)); z = rng.standard_normal((200000, 10))
for cyc, f in [('basket', 'eval_v6_armsnearest-learned_sel/eval_curves_v6_armsnearest-learned_sel.json'),
               ('direct', 'eval_v6_direct_llv4d_ft_armsnearest-learned_sel/eval_curves_v6_direct_llv4d_ft_armsnearest-learned_sel.json')]:
    C = json.load(open(R + f))['curves']
    def arr(a):
        cv = sorted(C[a], key=lambda e: e['seed']); return np.array([e['outcomes']['picked'] for e in cv], float), np.array([e['ep_time'] for e in cv], float)
    for sd in (0, 1):
        grid = sorted([a for a in C if a.startswith(f's{sd}@')], key=lambda a: int(a.split('@')[1])); K = len(grid)
        (pa, ta), (pb, tb) = arr(grid[-1]), arr(f'final{sd}')
        noise = np.std([fph(pa[i], ta[i]) - fph(pb[i], tb[i]) for i in idx]) / np.sqrt(2)
        sc = np.array([fph(*arr(a)) for a in grid])
        lead = (z[:, :K].max(1) - z[:, :K].mean(1)).mean() * noise
        print(f'{cyc} seed {sd}: K={K}; noise SD per model ~{noise:.1f} fruit/h; SD of snapshot scores {sc.std(ddof=1):.1f}; '
              f'observed winner - grid mean {sc.max() - sc.mean():+.1f}; expected from noise alone {lead:+.1f}')
