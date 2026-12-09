#!/usr/bin/env python3
"""
plot_pose_mask_figure.py

METHOD FIGURE: shows the 12 candidate pre-grasp poses around the current
target orange, with the reachability mask applied — legal poses filled,
masked-out (infeasible) poses hollow/grey.

Generated from the REAL environment (spawns a cluster, calls the real
_get_candidate_pose and action_masks), so the figure is provably faithful
to the implementation rather than hand-drawn.

Two panels:
  (a) side view  (x-z plane)  — shows the three rings
  (b) top view   (x-y plane)  — shows the four azimuths

Run with Gazebo + MoveIt up:
    python3 plot_pose_mask_figure.py
"""
import os
import numpy as np
import rclpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from orange_rl.cluster_foliage_env import ClusterFoliageEnv

OUT_DIR = os.path.expanduser("~/agri_ws/experiment_results")

LEGAL_C   = "#1c6b4f"   # green  — legal (mask allows)
ILLEGAL_C = "#b0b0b0"   # grey   — masked out
FRUIT_C   = "#e8913a"   # orange — the target fruit
OTHER_C   = "#f0c99a"   # pale   — other fruit
BRANCH_C  = "#6b4f2a"   # brown  — feeder branches


def main():
    rclpy.init()
    env = ClusterFoliageEnv(n_oranges=5, cluster_radius=0.12,
                            use_ik_mask=True, with_foliage=True)

    # Resample until we get an informative frame: some legal, some masked out.
    for attempt in range(15):
        env.reset()
        masks = env.action_masks()
        n_legal = int(np.sum(masks[:env.N_POSES]))
        if 3 <= n_legal <= 9:          # a mix — the interesting case
            break
    print(f"frame: {n_legal}/{env.N_POSES} poses legal")

    target = np.asarray(env.orange_position, dtype=float)
    poses = np.array([env._get_candidate_pose(i) for i in range(env.N_POSES)],
                     dtype=float)
    legal = np.asarray(masks[:env.N_POSES], dtype=bool)

    others = np.array([o["pos"] for o in env.oranges
                       if not o["picked"] and
                       not np.allclose(o["pos"], target, atol=1e-6)], dtype=float)
    branches = np.array([b["pos"] for b in env.branches], dtype=float) \
        if getattr(env, "branches", None) else np.empty((0, 3))

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))

    panels = [
        (axes[0], 0, 2, "x (m)", "z (m)", "(a) side view — three rings"),
        (axes[1], 0, 1, "x (m)", "y (m)", "(b) top view — four azimuths"),
    ]

    for ax, i, j, xl, yl, title in panels:
        # other fruit
        if len(others):
            ax.scatter(others[:, i], others[:, j], s=190, c=OTHER_C,
                       edgecolors="none", zorder=2)
        # branches
        if len(branches):
            ax.scatter(branches[:, i], branches[:, j], s=110, marker="s",
                       c=BRANCH_C, edgecolors="none", alpha=0.85, zorder=2)
        # target fruit
        ax.scatter(target[i], target[j], s=260, c=FRUIT_C,
                   edgecolors="black", linewidths=0.8, zorder=4)

        # candidate poses + approach arrows
        for k in range(env.N_POSES):
            p = poses[k]
            ok = legal[k]
            col = LEGAL_C if ok else ILLEGAL_C
            ax.annotate("", xy=(target[i], target[j]), xytext=(p[i], p[j]),
                        arrowprops=dict(arrowstyle="->", lw=1.0, color=col,
                                        alpha=0.9 if ok else 0.45,
                                        shrinkA=6, shrinkB=12), zorder=3)
            ax.scatter(p[i], p[j], s=85,
                       facecolors=col if ok else "none",
                       edgecolors=col, linewidths=1.4, zorder=5)

        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linestyle=":", alpha=0.4)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    handles = [
        Line2D([], [], marker="o", ls="none", markerfacecolor=LEGAL_C,
               markeredgecolor=LEGAL_C, markersize=8, label="Legal pose (mask allows)"),
        Line2D([], [], marker="o", ls="none", markerfacecolor="none",
               markeredgecolor=ILLEGAL_C, markersize=8, label="Masked out (infeasible)"),
        Line2D([], [], marker="o", ls="none", markerfacecolor=FRUIT_C,
               markeredgecolor="black", markersize=10, label="Target fruit"),
        Line2D([], [], marker="o", ls="none", markerfacecolor=OTHER_C,
               markeredgecolor="none", markersize=9, label="Other fruit"),
        Line2D([], [], marker="s", ls="none", markerfacecolor=BRANCH_C,
               markeredgecolor="none", markersize=8, label="Feeder branch"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    pdf = os.path.join(OUT_DIR, "fig_pose_mask.pdf")
    png = os.path.join(OUT_DIR, "fig_pose_mask.png")
    plt.savefig(pdf); plt.savefig(png, dpi=220)
    print(f"saved:\n  {pdf}\n  {png}")

    env.close()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
