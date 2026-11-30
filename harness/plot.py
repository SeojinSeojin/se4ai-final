#!/usr/bin/env python3
"""Histogram of new code per step, from the csv that measure.py writes (i.e. from git tags).

One line per treatment, mean over trials with a min..max band:
  new lines of code added at each step.
  --pct adds a top panel: % of the trial's new code added at each step (the spec's y-axis).

Usage:
  python harness/measure.py --prefix codex-low            # -> results/loc-codex-low.csv
  python harness/plot.py results/loc-codex-low.csv --treatments 1 2
Needs matplotlib.
"""
import argparse, csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {1: "T1 plain", 2: "T2 plain+reuse", 3: "T3 sklearn", 4: "T4 sklearn+reuse",
         5: "T5 ezr", 6: "T6 ezr+reuse", 7: "T7 by hand"}
COLORS = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728", 5: "#9467bd", 6: "#8c564b", 7: "#e377c2"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--treatments", type=int, nargs="*", help="default: all in the csv")
    ap.add_argument("--out", help="default: results/figures/hist_<csv stem>.png")
    ap.add_argument("--ymax", type=float, help="fixed top of the new-lines axis (same scale across figures)")
    ap.add_argument("--pct", action="store_true", help="also plot the %% of trial's new code panel (on top)")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.csv)))
    keep = set(a.treatments or {int(r["treatment"]) for r in rows})
    steps_per_domain = max(int(r["skill_idx"]) for r in rows)
    domains = {}
    vals = {"pct": defaultdict(list), "loc": defaultdict(list)}
    trials = defaultdict(set)
    for r in rows:
        t = int(r["treatment"])
        if t not in keep:
            continue
        d, s = int(r["domain"]), int(r["skill_idx"])
        step = (d - 1) * steps_per_domain + s
        domains[d] = r["domain_key"]
        vals["pct"][(t, step)].append(float(r["pct_of_trial"]))
        vals["loc"][(t, step)].append(int(r["new_loc"]))
        trials[t].add(r["trial"])

    plt.rcParams.update({"font.size": 14, "axes.labelsize": 15, "xtick.labelsize": 12, "ytick.labelsize": 13})
    labels = ([("pct", "% of trial's new code")] if a.pct else []) + [("loc", "new lines of code")]
    fig, axes = plt.subplots(len(labels), 1, figsize=(13, 4.5 * len(labels) + 1), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, (key, ylabel) in zip(axes, labels):
        for t in sorted(keep):
            xs = sorted(s for (tt, s) in vals[key] if tt == t)
            ys = [vals[key][(t, s)] for s in xs]
            mean = [sum(y) / len(y) for y in ys]
            ax.fill_between(xs, [min(y) for y in ys], [max(y) for y in ys], color=COLORS[t], alpha=0.15, lw=0)
            ax.plot(xs, mean, marker="o", ms=5, lw=2, color=COLORS[t], label=f"{NAMES[t]} (N={len(trials[t])})")
        for d in domains:
            if d > 1:
                ax.axvline((d - 1) * steps_per_domain + 0.5, color="grey", ls=":", lw=1)
        ax.set_ylabel(ylabel + "\n(mean, band = min..max)")
        ax.set_ylim(bottom=0, top=a.ymax if (key == "loc" and a.ymax) else ax.get_ylim()[1] * 1.08)
        ax.grid(axis="y", alpha=0.3)
    for d, name in domains.items():
        axes[0].text((d - 1) * steps_per_domain + (steps_per_domain + 1) / 2, axes[0].get_ylim()[1] * 0.97,
                     name, ha="center", va="top", color="grey", fontsize=15)
    axes[-1].set_xlabel("step (domain boundaries dotted)")
    axes[-1].set_xticks(range(1, len(domains) * steps_per_domain + 1))
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=min(len(keep), 4), fontsize=15, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92 if len(labels) == 1 else 0.95))

    out = Path(a.out or Path(__file__).resolve().parent.parent / "results" / "figures" / f"hist_{Path(a.csv).stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
