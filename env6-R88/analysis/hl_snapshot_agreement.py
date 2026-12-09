"""Offline, no simulator. [full knowledge], 6-R88, seed 0 of hier_v9if (basket) and hier_v9ifd (fruit to fruit).
Every saved sequencer snapshot (every 250 decisions) is asked for its greedy, masked choice on the same fixed
states: the nearest-first demonstration states (V5, training trees, 852 / 841 decisions). Reported on states with
>= 3 legal actions: agreement with nearest-first, share choosing LEAVE, and the share of choices that changed
since the previous snapshot. Run with the installed orange_rl (source install/setup.bash).
Caveat: these are nearest-first's states, not the learner's own; they measure the policy, not its fruit/h."""
import glob
import re

import numpy as np
import torch

from orange_rl.run_hier_experiments import SequencerDDQN

R = '/home/eue/agri_ws/experiment_results/env6-R88/'
for pre, demo in [('hier_v9if', 'demos_nearest_v9.npz'), ('hier_v9ifd', 'demos_nearest_v9d.npz')]:
    d = np.load(R + demo)
    obs = torch.tensor(d['obs'], dtype=torch.float32)
    mask = d['mask'].astype(bool)
    act = d['act']
    c = mask.sum(1) >= 3
    snaps = sorted(glob.glob(R + pre + '_snap_seed0_step*.zip'), key=lambda f: int(re.search(r'step(\d+)', f).group(1)))
    named = [('save-best', R + pre + '_seed0.zip'), ('final', R + pre + '_final_seed0.zip')]
    acts = {}
    for f in snaps + [x[1] for x in named]:
        m = SequencerDDQN.load(f, device='cpu')
        with torch.no_grad():
            q = m.q_net(obs).numpy()
        q[~mask] = -np.inf
        acts[f] = q.argmax(1)
    print(f'== {pre} seed 0: {len(act)} demonstration states, {c.sum()} with >= 3 legal actions')
    prev = None
    for f in snaps:
        s = int(re.search(r'step(\d+)', f).group(1))
        a = acts[f]
        line = f'  step {s:5d}: agree with nearest {np.mean(a[c] == act[c]):.2f}, LEAVE {np.mean(a == mask.shape[1] - 1):.2f}'
        if prev is not None:
            line += f', changed since previous snapshot {np.mean(a[c] != acts[prev][c]):.2f}'
        print(line)
        prev = f
    fin = acts[named[1][1]]
    for n, f in named:
        a = acts[f]
        print(f'  {n}: agree with nearest {np.mean(a[c] == act[c]):.2f}, differs from final {np.mean(a[c] != fin[c]):.2f}')
