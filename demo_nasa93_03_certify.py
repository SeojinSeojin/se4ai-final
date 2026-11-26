"""Compare NASA93 project outcomes after accounting for software size."""

import csv
from math import exp, log
from pathlib import Path
from random import Random
from statistics import mean, median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
BOOTSTRAPS = 10_000


def project_groups(rows, rating, outcome, comparison):
    groups = ([], [])
    for row in rows:
        label = row[rating].strip()
        size = row["Kloc+"].strip()
        value = row[outcome].strip()
        if label not in comparison or "?" in (size, value):
            continue
        group = groups[0] if label == comparison[0] else groups[1]
        group.append((log(float(size)), float(value)))
    return groups


def adjusted_ratio(first, second):
    """Fit log(outcome) with a common log-size slope and two group intercepts."""
    centers = [(mean(x for x, _ in group), mean(y for _, y in group))
               for group in (first, second)]
    centered = [(x - avg_x, y - avg_y)
                for group, (avg_x, avg_y) in zip((first, second), centers)
                for x, y in group]
    slope = sum(x * y for x, y in centered) / sum(x * x for x, _ in centered)
    (first_x, first_y), (second_x, second_y) = centers
    return exp((first_y - second_y) - slope * (first_x - second_x))


def summarize(groups, labels, units):
    for group, label in zip(groups, labels):
        print(f"  {label} ({len(group)} projects) had a median of "
              f"{median(value for _, value in group):,.1f} {units} before adjusting for size.")

    first, second = [[(size, log(value)) for size, value in group] for group in groups]
    ratio = adjusted_ratio(first, second)
    rng = Random(93)
    samples = [adjusted_ratio(rng.choices(first, k=len(first)),
                              rng.choices(second, k=len(second)))
               for _ in range(BOOTSTRAPS)]
    cutoffs = quantiles(samples, n=40, method="inclusive")
    lower, upper = cutoffs[0], cutoffs[-1]
    print(f"  At the same code size, the estimated ratio was {ratio:.2f}× "
          f"(95% bootstrap interval {lower:.2f}× to {upper:.2f}×).")
    return lower, upper


def main():
    with DATA.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))

    print("Do projects with top-rated analysts take less effort?")
    lower, upper = summarize(
        project_groups(rows, "acap", "Effort-", ("vh", "h", "n")),
        ("Very high analyst rating", "High or nominal analyst rating"),
        "staff-months",
    )
    if upper < 1:
        print("  The historical projects show a clear association with lower effort.")
    elif lower > 1:
        print("  The historical projects show an association with higher effort.")
    else:
        print("  The range includes equal effort. These projects give no clear basis "
              "for budgeting fewer staff-months for top-rated analysts.")
    print("  Staffing was observational, and project differences beyond code size could "
          "influence the result.")

    print("\nDo compressed schedules produce buggier software?")
    lower, upper = summarize(
        project_groups(rows, "sced", "Defects-", ("l", "n")),
        ("Compressed schedule rating", "Nominal schedule rating"),
        "estimated defects",
    )
    if lower > 1:
        print("  Compressed projects had higher defect estimates after adjusting for size.")
    elif upper < 1:
        print("  Compressed projects had lower defect estimates after adjusting for size.")
    else:
        print("  The range includes equal defect estimates at the same size.")
    print("  JPL experts supplied expected defect counts. This dataset cannot establish "
          "whether schedule compression increases bugs in shipped software.")
    print("  Source for defect counts: https://openscience.us/repo/effort/cocomo/nasa93.html")

    print("\nThe comparisons use projects with complete ratings, sizes and outcomes. "
          "The intervals resample projects within each rating group.")


if __name__ == "__main__":
    main()
