"""Estimate size-adjusted differences in effort and defects in NASA93."""
from math import expm1, log
from pathlib import Path
from random import Random
from statistics import fmean, median, quantiles

import ezr


def adjusted_effect(projects):
    """Fit log(outcome) to log(KLOC) and a binary group indicator."""
    size, group, outcome = zip(*projects)
    mean_size, mean_group, mean_outcome = map(fmean, (size, group, outcome))
    size_variance = sum((x - mean_size) ** 2 for x in size)
    if not size_variance:
        return None
    group_slope = sum((x - mean_size) * (g - mean_group)
                      for x, g in zip(size, group)) / size_variance
    residuals = [g - mean_group - group_slope * (x - mean_size)
                 for x, g in zip(size, group)]
    denominator = sum(r * r for r in residuals)
    if len(set(group)) < 2 or denominator < 1e-12:
        return None
    return sum(r * (y - mean_outcome)
               for r, y in zip(residuals, outcome)) / denominator


def report(table, rating, focal, reference, outcome, question, groups, unit,
           expected_direction):
    columns = {name: index for index, name in enumerate(table.names)}
    projects, raw = [], ([], [])
    for row in table.rows:
        level, size, value = (row[columns[name]]
                              for name in (rating, "Kloc+", outcome))
        if level not in {focal, *reference} or "?" in (size, value):
            continue
        if size <= 0 or value <= 0:
            continue
        group = int(level == focal)
        projects.append((log(size), group, log(value)))
        raw[group].append(value)

    print(question)
    print(f"  Compared {groups[1]} (n={len(raw[1])}) with "
          f"{groups[0]} (n={len(raw[0])}).")
    effect = adjusted_effect(projects) if projects else None
    if effect is None:
        print("  There are too few comparable projects to estimate a difference.")
        return

    rng = Random(42)
    estimates = []
    for _ in range(5000):
        sample = rng.choices(projects, k=len(projects))
        estimate = adjusted_effect(sample)
        if estimate is not None:
            estimates.append(estimate)
    low, high = quantiles(estimates, n=40, method="inclusive")[0::38]
    percent, lower, upper = (100 * expm1(x) for x in (effect, low, high))
    print(f"  Before adjusting for size, the medians were {median(raw[1]):,.1f} "
          f"and {median(raw[0]):,.1f} {unit}, respectively.")
    print(f"  At the same software size, the estimated difference was "
          f"{percent:+.1f}% (95% interval {lower:+.1f}% to {upper:+.1f}%).")
    if low <= 0 <= high:
        print("  The data are inconclusive. The interval includes no difference.")
    elif effect * expected_direction > 0:
        print("  The data support the proposed association.")
    else:
        print("  The data show an association in the opposite direction.")
    print()


def main():
    data = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(data)))
    print(f"NASA93 project evidence ({len(table.rows)} historical projects)\n")
    report(table, "acap", "vh", {"h", "n"}, "Effort-",
           "Do top-rated analysts need less effort?",
           ("high or nominal analyst capability", "very high analyst capability"),
           "staff-months", -1)
    report(table, "sced", "l", {"n"}, "Defects-",
           "Are projects on compressed schedules buggier?",
           ("nominal schedules", "compressed schedules"), "defects", 1)
    print("The analysis compares projects of the same size using a log-scale model.")
    print("Intervals come from resampling whole projects. Missing values and")
    print("nonpositive sizes or outcomes are excluded from each comparison.")
    print("These historical comparisons cannot establish cause and effect.")
    print("Other project differences may account for the results.")


if __name__ == "__main__":
    main()
