#!/usr/bin/env python3
"""Plot the validated CPU pilot summaries; requires matplotlib for rendering."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluations", type=Path)
    parser.add_argument("time", type=Path)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    outputs = [args.output_prefix.with_suffix(suffix) for suffix in (".png", ".svg")]
    if any(path.exists() for path in outputs):
        parser.error("refusing to overwrite an existing figure")
    sources = [json.loads(path.read_text()) for path in (args.evaluations, args.time)]
    arms = [("mc-chains-v1", "MC", "#526DAB"),
            ("lga-v1", "LGA", "#BD553E"),
            ("csa-v1", "CSA", "#318477")]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"})
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), sharey=True)
    for ax, source, title in zip(axes, sources,
                                ("Equal evaluation counts", "Equal search-time allowances")):
        if not source["validation"]["complete"]:
            raise ValueError("a complete validated summary is required")
        groups = source["groups"]
        budgets = list(dict.fromkeys(row["budget_value"] for row in groups))
        for arm_index, (key, label, color) in enumerate(arms):
            for position, budget in enumerate(budgets):
                group = next(row for row in groups
                             if row["budget_value"] == budget and row["strategy"] == key)
                result = group["quality"]["common"]["success"]["graph_top1_success"]
                x = position + (arm_index - 1) * 0.24
                percent = 100 * result["rate"]
                ax.bar(x, percent, width=0.21, color=color,
                       label=label if position == 0 else None, zorder=3)
                ax.text(x, percent + 2, f"{percent:.1f}%\n{result['count']}/{result['denominator']}",
                        ha="center", va="bottom", fontsize=10)
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.set_xticks(range(len(budgets)))
        if source["protocol"]["budget_mode"] == "evaluations":
            ax.set_xticklabels([f"{budget:,} evaluations" for budget in budgets])
        else:
            ax.set_xticklabels([f"{budget / 1000:g} s search" for budget in budgets])
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", alpha=0.20, zorder=0)
        ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=10)
    axes[0].set_ylabel("Top-1 success at RMSD ≤2 Å (%)")
    figure.suptitle("MC / LGA / CSA — controlled CPU pilot", fontsize=18,
                    fontweight="bold", y=1.00)
    figure.text(0.5, 0.02,
                "4 prepared complexes · 3 seeds · shared 16 starts · BFGS/Armijo · common output selection\n"
                "Equal-count quality: 12 paired cases. Timed quality: 36 dependent repeated observations; no confidence claim.",
                ha="center", fontsize=10, color="#444444")
    figure.tight_layout(rect=(0.01, 0.11, 0.99, 0.94), w_pad=3)
    for path in outputs:
        figure.savefig(path, dpi=180, bbox_inches="tight")
        if path.suffix == ".svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(figure)


if __name__ == "__main__":
    main()
