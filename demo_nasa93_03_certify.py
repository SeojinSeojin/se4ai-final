"""Estimate two size-adjusted associations in the NASA93dem project table."""

import csv
import math
import random
from pathlib import Path
from statistics import mean, quantiles


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"


def comparable_projects(rows, rating, groups, outcome):
    """Group complete observations by center and comparison group."""
    centers = {}
    for row in rows:
        center, level, size, value = (
            row[field].strip() for field in ("centerX", rating, "Kloc+", outcome)
        )
        if "?" in (center, level, size, value) or level not in groups:
            continue
        size, value = float(size), float(value)
        if size <= 0 or value <= 0:
            continue
        group = groups[level]
        by_group = centers.setdefault(center, ([], []))
        by_group[group].append((math.log(size), group, math.log(value)))
    # A center must have projects on both sides to inform the comparison.
    return [pair for pair in centers.values() if all(pair)]


def adjusted_difference(centers):
    """Fit log(outcome) on log(size) and group with a separate center intercept."""
    xx = xg = gg = xy = gy = 0.0
    for baseline, comparison in centers:
        projects = baseline + comparison
        avg_x, avg_g, avg_y = map(mean, zip(*projects))
        for size, group, outcome in projects:
            x, g, y = size - avg_x, group - avg_g, outcome - avg_y
            xx += x * x
            xg += x * g
            gg += g * g
            xy += x * y
            gy += g * y
    determinant = xx * gg - xg * xg
    if determinant <= 1e-12:
        return None
    return (xx * gy - xg * xy) / determinant


def report(rows, question, comparison, rating, groups, outcome, measure, direction):
    print(question)
    centers = comparable_projects(rows, rating, groups, outcome)
    estimate = adjusted_difference(centers)
    if estimate is None:
        print("  There are too few comparable projects to estimate a difference.\n")
        return

    rng = random.Random(93)
    samples = []
    for _ in range(5000):
        resampled = [
            tuple(rng.choices(group, k=len(group)) for group in pair)
            for pair in centers
        ]
        draw = adjusted_difference(resampled)
        if draw is not None:
            samples.append(draw)

    count = sum(len(baseline) + len(treated) for baseline, treated in centers)
    baseline_count = sum(len(baseline) for baseline, _ in centers)
    change = math.expm1(estimate)
    decrease = "fewer" if outcome == "Defects-" else "less"
    print(f"  {comparison.capitalize()} had an estimated "
          f"{abs(change):.0%} {decrease if change < 0 else 'more'} "
          f"{measure} at the same software size and center.")
    print(f"  Compared {count - baseline_count} projects of interest with "
          f"{baseline_count} comparison projects across {len(centers)} centers.")
    if len(samples) < 2:
        print("  The data could not support an uncertainty interval.\n")
        return
    percentiles = quantiles(samples, n=40, method="inclusive")
    low, high = percentiles[0], percentiles[-1]
    print(f"  95% bootstrap interval for the change in {measure} "
          f"runs from {math.expm1(low):+.0%} to {math.expm1(high):+.0%}.")
    if low <= 0 <= high:
        print("  The data leave room for a decrease or an increase.")
    elif (high < 0 and direction < 0) or (low > 0 and direction > 0):
        print("  The comparison supports the proposed relationship.")
    else:
        print("  The comparison points in the opposite direction from the proposed relationship.")
    print()


def main():
    with DATA.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))

    report(
        rows, "Do projects with top-rated analysts take less effort?",
        "projects with very-high-rated analysts versus those rated nominal or high",
        "acap", {"n": 0, "h": 0, "vh": 1}, "Effort-", "effort in staff-months", -1,
    )
    report(
        rows, "Do compressed schedules come with more defects?",
        "projects with compressed schedules versus those with nominal schedules",
        "sced", {"n": 0, "l": 1}, "Defects-", "defects", 1,
    )
    print("Schedule compression is identified by the low schedule rating. "
          "The file does not say how the defect counts were obtained.")
    print("The intervals resample projects within each center and rating group. "
          "These historical comparisons cannot establish cause and effect.")


if __name__ == "__main__":
    main()
