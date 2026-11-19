"""Explain a NASA software estimate and show the evidence for rejection."""

from pathlib import Path
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import fit, predict
from demo_nasa93_04_flow import TARGETS, recommendation
from demo_nasa93_05_blame import FACTORS, RATINGS


UNITS = ("staff-months", "defects")


def effort_comparisons(model, proposal, effort):
    """Find which typical inputs would lower the model's estimate most."""
    comparisons = []
    for column in model.x:
        actual = proposal[column.at]
        typical = ezr.mid(column)
        if actual == "?" or actual == typical:
            continue
        alternative = proposal.copy()
        alternative[column.at] = typical
        revised = predict(model, alternative)["Effort-"]
        if revised is not None and revised < effort:
            if column.txt == "Kloc":
                label = f"Planned size of {actual:g} vs {typical:g} thousand lines"
            else:
                label = (f"{FACTORS[column.txt].capitalize()} rated "
                         f"{RATINGS.get(actual, actual)} vs {RATINGS.get(typical, typical)}")
            comparisons.append((effort - revised, label, revised))
    return sorted(comparisons, reverse=True)[:3]


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    project_at, size_at = map(source.names.index, ("idX", "Kloc+"))
    outcome_at = [source.names.index(target) for target in TARGETS]
    features = {column.txt for column in source.x} | {"Kloc+"}

    rejected = []
    for index, proposal in enumerate(source.rows):
        history = source.rows[:index] + source.rows[index + 1:]
        size = proposal[size_at]
        benchmarks = []
        for at in outcome_at:
            rates = [row[at] / row[size_at] for row in history
                     if row[at] != "?" and row[size_at] != "?" and row[size_at] > 0]
            benchmarks.append((median(rates), quantiles(rates, method="inclusive")[2]))
        model = fit(source, history, features, TARGETS)
        estimates = predict(model, proposal)
        if recommendation(estimates, size, benchmarks)[0] == "Reject":
            rejected.append((estimates["Effort-"], proposal, model, estimates, benchmarks))

    if not rejected:
        print("No historical proposal replay crossed the rejection cutoffs.")
        return

    effort, proposal, model, estimates, benchmarks = max(rejected, key=lambda item: item[0])
    size = proposal[size_at]
    print(f"NASA project {proposal[project_at]} is the costliest estimated rejection "
          f"in this replay, at {size:g} thousand lines of code.")
    print("We set this project's actual results aside. Estimates average up to 30 "
          "similar projects with recorded results, matched on planned size and ratings.")

    print("\nWhy do we expect this project to be expensive?")
    typical_effort = median(row[outcome_at[0]] for row in model.rows
                            if row[outcome_at[0]] != "?")
    print(f"We estimate {effort:,.1f} staff-months. The median completed project "
          f"used {typical_effort:,.1f} staff-months.")
    comparisons = effort_comparisons(model, proposal, effort)
    if comparisons:
        print("Changing one input at a time to a typical historical value gives these "
              "lower estimates. Each change can bring different projects into the comparison.")
        for _, label, revised in comparisons:
            print(f"  {label} — estimated effort falls to {revised:,.1f} staff-months.")
        print("These comparisons explain the estimate. Actual savings would need "
              "evidence from comparable changes on real projects.")
    else:
        print("Changing individual inputs to typical historical values did not lower the estimate.")

    print("\nWhy recommend rejection, and how did the closest projects turn out?")
    print(f"We estimate {estimates['Defects-']:,.0f} defects. The demo recommends "
          "rejection if either estimated rate exceeds the historical 75th percentile.")
    for target, unit, (_, upper) in zip(TARGETS, UNITS, benchmarks):
        rate = estimates[target] / size
        result = "above" if rate > upper else "at or below"
        print(f"  {rate:,.1f} {unit} per thousand lines, {result} the {upper:,.1f} cutoff.")
    print("These historical cutoffs stand in for the office's budget and quality limits.")
    print("Five closest completed projects, in order of similarity, with recorded outcomes")
    peers = sorted(model.rows, key=lambda row: ezr.xdist(model, proposal, row))[:5]
    for row in peers:
        values = [f"{row[at]:,.1f}" if row[at] != "?" else "unknown" for at in outcome_at]
        print(f"  Project {row[project_at]} — {row[size_at]} thousand lines, "
              f"{values[0]} staff-months, {values[1]} defects.")


if __name__ == "__main__":
    main()
