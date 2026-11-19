"""Compare effort and defects in the NASA93dem project records."""

import csv
import math
import random
from pathlib import Path
from statistics import fmean, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
RESAMPLES = 10_000


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            project = {}
            for header, raw in row.items():
                name = header.strip()
                if name.endswith("X") or raw is None:
                    continue
                value = raw.strip()
                if value not in {"", "?"}:
                    project[name] = float(value) if name[0].isupper() else value
            yield project


def adjusted_gap(rows):
    """Coefficient on group in log(outcome) ~ intercept + group + log(size)."""
    groups, sizes, outcomes = zip(*rows)
    group_mean = fmean(groups)
    size_mean = fmean(sizes)
    outcome_mean = fmean(outcomes)
    group_var = size_var = group_size = group_outcome = size_outcome = 0.0
    for group, size, outcome in rows:
        group -= group_mean
        size -= size_mean
        outcome -= outcome_mean
        group_var += group * group
        size_var += size * size
        group_size += group * size
        group_outcome += group * outcome
        size_outcome += size * outcome
    determinant = group_var * size_var - group_size ** 2
    if determinant <= 1e-12:
        return None
    return (size_var * group_outcome - group_size * size_outcome) / determinant


def report(projects, rating, focal, reference, outcome, group_labels, unit, expected, rng):
    rows = []
    for project in projects:
        level = project.get(rating)
        size = project.get("Kloc+", 0)
        value = project.get(outcome, 0)
        if level in focal | reference and size > 0 and value > 0:
            rows.append((level in focal, math.log(size), math.log(value)))

    count = sum(group for group, _, _ in rows)
    print(f"{group_labels[0]} ({count} projects) vs. "
          f"{group_labels[1]} ({len(rows) - count} projects).")
    estimate = adjusted_gap(rows) if rows else None
    if estimate is None:
        print("There are too few comparable records for a size-adjusted estimate.")
        return

    draws = []
    for _ in range(RESAMPLES):
        gap = adjusted_gap(rng.choices(rows, k=len(rows)))
        if gap is not None:
            draws.append(gap)
    if len(draws) < 0.95 * RESAMPLES:
        print("There are too few comparable records for a reliable uncertainty range.")
        return

    # Two 97.5% intervals give about 95% joint coverage by Bonferroni.
    cuts = quantiles(draws, n=80, method="inclusive")
    lower, upper = cuts[0], cuts[-1]
    if lower <= 0 <= upper:
        print(f"The data show no clear difference in {unit} at the same code size.")
    else:
        direction = "lower" if upper < 0 else "higher"
        answer = "Yes" if direction == expected else "The records show the opposite"
        print(f"{answer}. The first group had {direction} {unit} at the same code size.")

    print(f"Estimated difference in {unit} for the first group "
          f"{math.expm1(estimate):+.1%} "
          f"(97.5% bootstrap interval {math.expm1(lower):+.1%} to {math.expm1(upper):+.1%}).")


def main():
    projects = list(read_projects())
    rng = random.Random(93)

    print("Do top-rated analysts need fewer staff-months?")
    report(projects, "acap", {"vh"}, {"h", "n"}, "Effort-",
           ("Very-high analyst capability", "High or nominal analyst capability"),
           "staff-months", "lower", rng)

    print("\nDo compressed schedules produce buggier software?")
    report(projects, "sced", {"l"}, {"n"}, "Defects-",
           ("Compressed schedules", "Nominal schedules"),
           "defect counts", "higher", rng)

    print("\nThe analysis compares projects at the same code size and resamples "
          "project records to estimate uncertainty across both questions. "
          "Staffing and schedule choices may also reflect differences in project "
          "complexity or other factors. The file gives defect counts without "
          "identifying which defects reached users.")


if __name__ == "__main__":
    main()
