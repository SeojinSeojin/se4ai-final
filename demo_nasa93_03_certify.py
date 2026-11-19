"""Estimate two size-adjusted associations in the NASA93 MOOT data."""

import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
BOOTSTRAPS = 5000


def load_rows():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        for raw in reader:
            yield {
                name: None if value.strip() == "?" else
                float(value) if name[0].isupper() else value.strip()
                for name, value in raw.items()
            }


def within_center_effect(centers):
    """Fit log(outcome) on group, log(size), and a separate center intercept."""
    xx = zz = xz = xy = zy = 0.0
    for rows in centers:
        groups, sizes, outcomes = zip(*rows)
        group_mean = statistics.fmean(groups)
        size_mean = statistics.fmean(sizes)
        outcome_mean = statistics.fmean(outcomes)
        for group, size, outcome in rows:
            x, z, y = group - group_mean, size - size_mean, outcome - outcome_mean
            xx += x * x
            zz += z * z
            xz += x * z
            xy += x * y
            zy += z * y
    determinant = xx * zz - xz * xz
    if determinant <= 1e-12:
        return None
    return (xy * zz - zy * xz) / determinant


def compare(rows, rating, exposed, baseline, outcome):
    strata = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        level, size, value = row[rating], row["Kloc+"], row[outcome]
        if level not in exposed | baseline or None in (size, value, row["centerX"]):
            continue
        if size <= 0 or value <= 0:
            continue
        group = int(level in exposed)
        # Keep both records with the same project ID together when resampling.
        strata[row["centerX"]][group][row["idX"]].append(
            (group, math.log(size), math.log(value))
        )

    counts = [0, 0]
    centers = []
    for groups in strata.values():
        if len(groups) != 2:
            continue
        blocks = [list(groups[group].values()) for group in (0, 1)]
        centers.append(blocks)
        for group, projects in enumerate(blocks):
            counts[group] += sum(map(len, projects))

    observed = within_center_effect([
        [row for projects in center for project in projects for row in project]
        for center in centers
    ])
    if observed is None:
        raise ValueError(f"Insufficient overlap to estimate the effect of {rating}")

    rng = random.Random(93)
    estimates = []
    for _ in range(BOOTSTRAPS):
        sample = [
            [row for projects in center
             for project in rng.choices(projects, k=len(projects)) for row in project]
            for center in centers
        ]
        estimate = within_center_effect(sample)
        if estimate is not None:
            estimates.append(estimate)
    low, *_, high = statistics.quantiles(estimates, n=40, method="inclusive")
    return [100 * math.expm1(x) for x in (observed, low, high)], counts, len(centers)


def report(result, group, reference, unit, desired_direction):
    (effect, low, high), (reference_n, group_n), centers = result
    if low <= 0 <= high:
        print(f"  The data do not give a clear answer about {desired_direction}.")
    elif (desired_direction == "lower effort" and high < 0) or (
        desired_direction == "more defects" and low > 0
    ):
        print(f"  The data support an association with {desired_direction}.")
    elif desired_direction == "more defects":
        print("  Compressed schedules were associated with fewer recorded defects.")
    else:
        print("  Top-rated analysts were associated with higher effort.")
    direction = "higher" if effect >= 0 else "lower"
    print(f"  At the same code size and within the same center, {unit} were estimated")
    print(f"  to be {abs(effect):.1f}% {direction} for {group} than for {reference}.")
    print(f"  95% uncertainty interval: {low:+.1f}% to {high:+.1f}% (0% is no difference).")
    print(f"  Compared {group_n} and {reference_n} records, respectively, across")
    print(f"  {centers} centers with both groups.")
    if group_n < 10:
        print("  The small top-rated group limits how broadly this result applies.")


def main():
    rows = list(load_rows())
    print("Do top-rated analysts need less effort?")
    report(compare(rows, "acap", {"vh"}, {"h", "n"}, "Effort-"),
           "very-high-rated analysts", "high- or nominal-rated analysts",
           "staff-months", "lower effort")

    print("\nDo compressed schedules produce more defects?")
    report(compare(rows, "sced", {"l"}, {"n"}, "Defects-"),
           "compressed schedules", "nominal schedules", "recorded defects",
           "more defects")

    print("\nThe intervals come from resampling project IDs within center and rating group.")
    print("These historical comparisons cannot establish what would happen if you")
    print("changed staffing or squeezed a deadline on a new project.")


if __name__ == "__main__":
    main()
