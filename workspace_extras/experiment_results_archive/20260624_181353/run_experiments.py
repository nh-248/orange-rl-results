#!/usr/bin/env python3
"""
run_experiments.py

One script for the whole week of trials. It runs the experiments in
PRIORITY ORDER so that if you run out of time, the most important
results are already done:

  CORE (always runs):
    1. Masked vs Unmasked ablation, over SEEDS         <- strongest result
    2. gamma = 0.0 vs gamma = 0.95 contrast, over SEEDS <- "why DQN not a classifier" probe

  OPTIONAL (only if RUN_FULL_SWEEP = True, flip it if week 1 has spare cycles):
    3. Full gamma sweep [0.0, 0.5, 0.9, 0.99, 1.0], over SEEDS

For every (condition, seed) it trains a fresh model, then evaluates it
over EVAL_EPISODES and records the metrics that actually matter for the
paper:
    - oranges_cleared_per_episode   (the headline MDP metric)
    - ep_len                        (was it ~1 like the old bandit, or multi-step?)
    - success/skip/collision tallies
    - masking_overhead_s            (IK-sweep wall-clock, for the cost table)

Results are written to results.json (and a flat results.csv) so the
paper figures can be generated without re-running anything.

Launch order:
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
  T3: python3 run_experiments.py
"""
import os
import csv
import json
import time
import numpy as np
import rclpy
import torch

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv
from orange_rl.masked_dqn import MaskedDQN

# ─────────────────────────── CONFIG ───────────────────────────
SEEDS              = [0, 1, 2]      # bump to [0,1,2,3,4] if time allows
TOTAL_TIMESTEPS    = 3_000          # per training run
EVAL_EPISODES      = 30             # per trained model
N_ORANGES          = 4
CLUSTER_RADIUS     = 0.18

RUN_FULL_SWEEP     = False          # flip True only if week 1 has spare cycles
GAMMA_CONTRAST     = [0.0, 0.95]
GAMMA_FULL_SWEEP   = [0.0, 0.5, 0.9, 0.99, 1.0]

# DQN hyperparameters (shared across all conditions for fair comparison)
HYPERPARAMS = dict(
    learning_rate=1e-3,
    batch_size=32,
    buffer_size=2_000,
    learning_starts=200,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    policy_kwargs=dict(net_arch=[128, 128]),
    verbose=0,
)

OUT_DIR = os.path.expanduser('~/agri_ws/experiment_results')
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────── helper: one run ──────────────────────
def set_global_seeds(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(seed):
    env = ClusterOrangeApproachEnv(n_oranges=N_ORANGES, cluster_radius=CLUSTER_RADIUS)
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def evaluate(model, env, masked, n_episodes):
    """Run n_episodes greedily and return per-episode metrics."""
    cleared, ep_lens, overheads = [], [], []
    successes = skips = collisions = 0

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done:
            if masked:
                masks = env.unwrapped.action_masks()
                obs_t = torch.as_tensor(obs).float().unsqueeze(0)
                with torch.no_grad():
                    q = model.policy.q_net(obs_t).numpy()[0]
                q[~masks] = -1e9
                action = int(np.argmax(q))
            else:
                action, _ = model.predict(obs, deterministic=True)
                action = int(action)

            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            if reward >= 9.0:
                successes += 1
            elif info.get("skipped"):
                skips += 1
            elif reward <= -9.0:
                collisions += 1
            done = terminated or truncated

        n_picked = sum(1 for o in env.unwrapped.oranges if o["picked"])
        cleared.append(n_picked)
        ep_lens.append(steps)
        overheads.append(env.unwrapped.get_episode_masking_overhead())

    return dict(
        oranges_cleared_mean=float(np.mean(cleared)),
        oranges_cleared_std=float(np.std(cleared)),
        ep_len_mean=float(np.mean(ep_lens)),
        successes=successes,
        skips=skips,
        collisions=collisions,
        masking_overhead_s_mean=float(np.mean(overheads)),
        per_episode_cleared=cleared,
    )


def train_and_eval(condition_name, masked, gamma, seed):
    """One full (condition, seed) cell: fresh env+model, train, evaluate."""
    print(f'\n=== {condition_name} | gamma={gamma} | seed={seed} ===')
    set_global_seeds(seed)
    env = make_env(seed)

    ModelClass = MaskedDQN if masked else DQN
    model = ModelClass("MlpPolicy", env, gamma=gamma, seed=seed, **HYPERPARAMS)

    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    train_s = time.time() - t0

    metrics = evaluate(model, env, masked=masked, n_episodes=EVAL_EPISODES)
    metrics.update(condition=condition_name, masked=masked, gamma=gamma,
                   seed=seed, train_seconds=train_s)
    env.close()

    print(f'    cleared={metrics["oranges_cleared_mean"]:.2f}'
          f'±{metrics["oranges_cleared_std"]:.2f} '
          f'ep_len={metrics["ep_len_mean"]:.2f} '
          f'mask_overhead={metrics["masking_overhead_s_mean"]:.2f}s '
          f'train={train_s:.0f}s')
    return metrics


def save(results):
    with open(os.path.join(OUT_DIR, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    keys = ['condition', 'masked', 'gamma', 'seed', 'oranges_cleared_mean',
            'oranges_cleared_std', 'ep_len_mean', 'successes', 'skips',
            'collisions', 'masking_overhead_s_mean', 'train_seconds']
    with open(os.path.join(OUT_DIR, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f'\n[saved] {OUT_DIR}/results.json and results.csv  ({len(results)} rows)')


# ─────────────────────────── main ─────────────────────────────
def main():
    rclpy.init()
    results = []
    grand_t0 = time.time()

    # ---- EXPERIMENT 1 (CORE): masked vs unmasked, fixed gamma=0.95 ----
    print('\n########## CORE 1: MASKED vs UNMASKED ##########')
    for seed in SEEDS:
        results.append(train_and_eval('masked',   masked=True,  gamma=0.95, seed=seed))
        save(results)
        results.append(train_and_eval('unmasked', masked=False, gamma=0.95, seed=seed))
        save(results)

    # ---- EXPERIMENT 2 (CORE): gamma contrast, masked ----
    print('\n########## CORE 2: gamma=0.0 vs gamma=0.95 ##########')
    for gamma in GAMMA_CONTRAST:
        for seed in SEEDS:
            results.append(train_and_eval(f'gamma_{gamma}', masked=True, gamma=gamma, seed=seed))
            save(results)

    # ---- EXPERIMENT 3 (OPTIONAL): full gamma sweep ----
    if RUN_FULL_SWEEP:
        print('\n########## OPTIONAL: FULL gamma SWEEP ##########')
        for gamma in GAMMA_FULL_SWEEP:
            if gamma in GAMMA_CONTRAST:
                continue  # already done in CORE 2
            for seed in SEEDS:
                results.append(train_and_eval(f'gamma_{gamma}', masked=True, gamma=gamma, seed=seed))
                save(results)

    save(results)
    print(f'\nALL DONE in {(time.time()-grand_t0)/60:.1f} min. '
          f'{len(results)} (condition,seed) cells.')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
