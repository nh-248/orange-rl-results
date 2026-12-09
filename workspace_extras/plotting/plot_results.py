#!/usr/bin/env python3
"""
plot_results.py

Reads ~/agri_ws/experiment_results/results.json and saves comparison
charts as PNG files into ~/agri_ws/experiment_results/plots/.
Safe to re-run at any time as more cells complete -- it just regenerates
the charts from whatever data exists so far.

Requires matplotlib:
    pip install matplotlib --break-system-packages   (if not already installed)

Usage:
    python3 plot_results.py
"""
import os
import json
import matplotlib
matplotlib.use('Agg')  # no display needed, just save PNG files
import matplotlib.pyplot as plt
import numpy as np

RESULTS_PATH = os.path.expanduser('~/agri_ws/experiment_results/results.json')
PLOT_DIR = os.path.expanduser('~/agri_ws/experiment_results/plots')


def load_results():
    if not os.path.exists(RESULTS_PATH):
        print(f'No results file found yet at {RESULTS_PATH}')
        return []
    with open(RESULTS_PATH) as f:
        return json.load(f)


def group_by(results, key):
    groups = {}
    for r in results:
        groups.setdefault(r[key], []).append(r)
    return groups

def agg(cells, field):
    """Across-SEED mean and std: computed over each seed's mean, NOT by
    averaging the within-seed stds (which would be the wrong error bar)."""
    seed_means = [c[field] for c in cells]
    return float(np.mean(seed_means)), float(np.std(seed_means))

def bar_with_error(ax, labels, means, stds, title, ylabel, color='steelblue'):
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=5, color=color, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=0.3)
    for i, m in enumerate(means):
        ax.text(i, m + (max(means) * 0.03 if max(means) > 0 else 0.05),
                 f'{m:.2f}', ha='center', fontsize=9)


def plot_masked_vs_unmasked(results, out_dir):
    by_cond = group_by(results, 'condition')
    masked = by_cond.get('masked', [])
    unmasked = by_cond.get('unmasked', [])
    if not masked and not unmasked:
        print('Skipping masked-vs-unmasked plot (no data yet)')
        return

    labels = []
    cleared_means, cleared_stds = [], []
    eplen_means, eplen_stds = [], []
    overhead_means, overhead_stds = [], []
    
    if masked:
        labels.append(f'Masked (n={len(masked)})')
        m, s = agg(masked, 'oranges_cleared_mean');      cleared_means.append(m);  cleared_stds.append(s)
        m, s = agg(masked, 'ep_len_mean');               eplen_means.append(m);    eplen_stds.append(s)
        m, s = agg(masked, 'masking_overhead_s_mean');   overhead_means.append(m); overhead_stds.append(s)
    if unmasked:
        labels.append(f'Unmasked (n={len(unmasked)})')
        m, s = agg(unmasked, 'oranges_cleared_mean');    cleared_means.append(m);  cleared_stds.append(s)
        m, s = agg(unmasked, 'ep_len_mean');             eplen_means.append(m);    eplen_stds.append(s)
        m, s = agg(unmasked, 'masking_overhead_s_mean'); overhead_means.append(m); overhead_stds.append(s)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    bar_with_error(axes[0], labels, cleared_means, cleared_stds,
                    'Oranges Cleared per Episode (4 max)', 'oranges cleared',
                    color='darkorange')
    bar_with_error(axes[1], labels, eplen_means, eplen_stds,
                    'Mean Episode Length', 'steps', color='seagreen')
    bar_with_error(axes[2], labels, overhead_means, overhead_stds,
                    'Mean Masking Overhead per Episode', 'seconds',
                    color='slateblue')
    fig.suptitle('Masked vs Unmasked DQN -- Cluster Environment', fontsize=13)
    fig.tight_layout()
    path = os.path.join(out_dir, 'fig_masking.pdf')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'Saved: {path}')


def plot_gamma_contrast(results, out_dir):
    by_cond = group_by(results, 'condition')
    gamma_conditions = {k: v for k, v in by_cond.items() if k.startswith('gamma_')}
    if not gamma_conditions:
        print('Skipping gamma plot (no data yet)')
        return

    # sort by the actual gamma value, not the string label
    sorted_items = sorted(gamma_conditions.items(),
                           key=lambda kv: kv[1][0]['gamma'])
    labels = [f'γ={cells[0]["gamma"]} (n={len(cells)})' for _, cells in sorted_items]
    cleared_means = [agg(cells, 'oranges_cleared_mean')[0] for _, cells in sorted_items]
    cleared_stds  = [agg(cells, 'oranges_cleared_mean')[1] for _, cells in sorted_items]
    eplen_means   = [agg(cells, 'ep_len_mean')[0] for _, cells in sorted_items]
    eplen_stds    = [agg(cells, 'ep_len_mean')[1] for _, cells in sorted_items]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    bar_with_error(axes[0], labels, cleared_means, cleared_stds,
                    'Oranges Cleared per Episode vs γ', 'oranges cleared',
                    color='darkorange')
    bar_with_error(axes[1], labels, eplen_means, eplen_stds,
                    'Mean Episode Length vs γ', 'steps', color='seagreen')
    fig.suptitle('Discount Factor (γ) Contrast -- Masked DQN', fontsize=13)
    fig.tight_layout()
    path = os.path.join(out_dir, 'fig_gamma.pdf')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'Saved: {path}')


def plot_per_episode_cleared(results, out_dir):
    """Distribution of oranges-cleared across individual eval episodes,
    one line/marker set per completed cell -- useful to see consistency."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for r in results:
        per_ep = r.get('per_episode_cleared')
        if not per_ep:
            continue
        label = f'{r["condition"]} seed={r["seed"]}'
        ax.plot(range(1, len(per_ep) + 1), per_ep, marker='o',
                 markersize=3, linewidth=1, alpha=0.7, label=label)
    ax.set_xlabel('Evaluation episode #')
    ax.set_ylabel('Oranges cleared')
    ax.set_title('Per-Episode Clearing Consistency')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    path = os.path.join(out_dir, 'per_episode_cleared.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'Saved: {path}')


def main():
    results = load_results()
    if not results:
        print('Nothing to plot yet -- check back once at least one cell finishes.')
        return

    os.makedirs(PLOT_DIR, exist_ok=True)
    print(f'Loaded {len(results)} completed cells. Generating plots...\n')

    plot_masked_vs_unmasked(results, PLOT_DIR)
    plot_gamma_contrast(results, PLOT_DIR)
    plot_per_episode_cleared(results, PLOT_DIR)

    print(f'\nAll available plots saved to: {PLOT_DIR}')
    print('Re-run this script any time as more cells complete.')


if __name__ == '__main__':
    main()
