#!/usr/bin/env python3
"""
plot_masking_ladder.py

Grouped bar chart: proportion of cluster cleared, masked vs unmasked,
across the three environments (baseline / obstacle / foliage).

Numbers are the masked-vs-unmasked cells (gamma=0.95) from each experiment's
final CSV, normalised to PROPORTION cleared because the environments differ in
cluster size (baseline/obstacle: N=4; foliage: N=5).

Reads the three result CSVs directly and computes means/stds over seeds, so the
figure always reflects the real data. Saves a PDF (vector, for LaTeX) and a PNG.

Run:  python3 plot_masking_ladder.py
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.expanduser("~/agri_ws/experiment_results")

# (label, csv filename, N oranges, masked-condition-name, unmasked-condition-name)
ENVIRONMENTS = [
    ("Baseline\n(no obstacle)", "results.csv",            4, "masked",       "unmasked"),
    ("Obstacle\n(1 branch)",    "results_obstacle.csv",   4, "obs_masked",   "obs_unmasked"),
    ("Foliage\n(2 branches)",   "results_foliage_run2.csv", 5, "fol_masked", "fol_unmasked"),
]


def cleared_for(csv_path, condition, n_oranges):
    """Return list of per-seed proportion-cleared for a given condition name."""
    props = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("condition") == condition:
                props.append(float(r["oranges_cleared_mean"]) / n_oranges)
    return props


def main():
    labels, masked_mean, masked_std, unmasked_mean, unmasked_std = [], [], [], [], []

    for label, fname, n, mcond, ucond in ENVIRONMENTS:
        path = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(path):
            print(f"WARNING: {path} not found — skipping {label}")
            continue
        m = cleared_for(path, mcond, n)
        u = cleared_for(path, ucond, n)
        if not m or not u:
            print(f"WARNING: could not find conditions {mcond}/{ucond} in {fname}")
            print("  (check the condition names in your CSV match ENVIRONMENTS)")
            continue
        labels.append(label)
        masked_mean.append(np.mean(m));   masked_std.append(np.std(m))
        unmasked_mean.append(np.mean(u)); unmasked_std.append(np.std(u))
        print(f"{label.splitlines()[0]:20s}  masked {np.mean(m):.2f}  "
              f"unmasked {np.mean(u):.2f}")

    x = np.arange(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    b1 = ax.bar(x - w/2, masked_mean, w, yerr=masked_std, capsize=4,
                label="Masked", color="#1c6b4f", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w/2, unmasked_mean, w, yerr=unmasked_std, capsize=4,
                label="Unmasked", color="#c9a13b", edgecolor="black", linewidth=0.6)

    ax.set_ylabel("Proportion of cluster cleared")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)

    # value labels on bars
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    out_pdf = os.path.join(RESULTS_DIR, "fig_masking_ladder.pdf")
    out_png = os.path.join(RESULTS_DIR, "fig_masking_ladder.png")
    plt.savefig(out_pdf); plt.savefig(out_png, dpi=200)
    print(f"\nSaved:\n  {out_pdf}\n  {out_png}")


if __name__ == "__main__":
    main()
