"""Create publication-readable figures from the saved measurements."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ["initial", "feedback", "random_search", "no_diagnosis", "fixed_radius",
           "no_feedback", "no_rollback", "random_budget", "grid_feedback"]
LABELS = ["Initial", "Feedback", "Random search", "No diagnosis", "Fixed radius",
          "No diagnosis\n+ radius", "No rollback", "One-shot random", "Grid on feedback"]
COLORS = ["#A5AAB3", "#9F2457", "#416F9E", "#6B8E23", "#C07A2C", "#74A79D",
          "#A18B5B", "#8C91AC", "#454F60"]
LOOP_METHODS = ["feedback", "no_diagnosis", "fixed_radius", "no_feedback"]
LOOP_LABELS = ["Feedback", "No diagnosis", "Fixed radius", "No diagnosis + radius"]
LOOP_COLORS = ["#9F2457", "#6B8E23", "#C07A2C", "#74A79D"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    output = args.results / "figures"
    output.mkdir(exist_ok=True)
    metrics = json.loads((args.results / "metrics.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(8, 4.0), constrained_layout=True)
    for index, method in enumerate(METHODS):
        values = np.array([row["test_loss"] for row in metrics if row["method"] == method])
        ax.bar(index, values.mean(), color=COLORS[index], width=0.68, alpha=0.87)
        ax.errorbar(index, values.mean(), yerr=values.std(ddof=1) if len(values) > 1 else 0,
                    color="#1E2530", capsize=3.5, linewidth=1)
        offsets = np.linspace(-0.18, 0.18, len(values))
        ax.scatter(index + offsets, values, color="#1E2530", s=11, zorder=3)
        ax.text(index, values.max() + 0.035, f"{values.mean():.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(METHODS)), LABELS, rotation=16, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Test referral loss (lower is better)")
    ax.set_title("Final test results across ten crowd seeds", loc="left", fontsize=12)
    ax.grid(axis="y", alpha=0.18)
    fig.savefig(output / "test_loss.png", dpi=240)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), constrained_layout=True)
    handles = {}
    for method, label, color in [("no_diagnosis", "No diagnosis", "#6B8E23"),
                                 ("fixed_radius", "Fixed radius", "#C07A2C"),
                                 ("no_feedback", "No diagnosis + radius", "#74A79D"),
                                 ("feedback", "Feedback", "#9F2457")]:
        curves = []
        for path in sorted((args.results / "runs").glob(f"seed_*/{method}/iterations.jsonl")):
            logs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            curves.append([logs[0]["feedback_before"]["loss"]] + [row["feedback_after"]["loss"] for row in logs])
        curves = np.array(curves)
        width = 2.1 if method == "feedback" else 1.4
        line, = axes[0].plot(np.arange(curves.shape[1]), curves.mean(axis=0), label=label,
                             color=color, linewidth=width, marker="o", markersize=3,
                             zorder=5 if method == "feedback" else 3,
                             alpha=0.95 if method == "feedback" else 0.8)
        handles[method] = line
    order = ["feedback", "no_diagnosis", "fixed_radius", "no_feedback"]
    axes[0].legend([handles[m] for m in order], [handles[m].get_label() for m in order],
                   frameon=False, fontsize=7.5)
    axes[0].set_xlabel("Improvement round")
    axes[0].set_ylabel("Feedback consensus loss")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.18)
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[0].set_title("Accepted harness trajectory (mean)", loc="left", fontsize=11)
    example = args.results / "runs" / "seed_33" / "feedback" / "iterations.jsonl"
    if not example.exists():
        example = next((args.results / "runs").glob("seed_*/feedback/iterations.jsonl"))
    logs = [json.loads(line) for line in example.read_text(encoding="utf-8").splitlines()]
    for slot in range(3):
        axes[1].plot([row["round"] for row in logs],
                     [row["candidates"][slot]["feedback"]["loss"] for row in logs],
                     marker="o", markersize=3, linewidth=1.1, label=f"Candidate {slot}")
    wins = [row["round"] for row in logs if row["accepted"]]
    axes[1].plot([row["round"] for row in logs], [row["feedback_after"]["loss"] for row in logs],
                 color="#9F2457", linewidth=2, linestyle="--", label="Inherited state")
    axes[1].scatter(wins, [row["feedback_after"]["loss"] for row in logs if row["accepted"]],
                    marker="o", s=26, color="#9F2457", zorder=4)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Improvement round")
    axes[1].set_ylabel("Feedback consensus loss")
    axes[1].grid(alpha=0.18)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_title("Candidate selection in seed 33", loc="left", fontsize=11)
    fig.savefig(output / "iteration_curves.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
