"""Check two claims about analyst capability and schedule in NASA93."""

from pathlib import Path
from random import Random
from statistics import median

import ezr


def shuffle_test(first, second, trials=9999):
    """Estimate a two-sided p-value for the difference in group medians."""
    gap = abs(median(first) - median(second))
    pooled = first + second
    split = len(first)
    rng = Random(93)
    as_extreme = 0
    for _ in range(trials):
        rng.shuffle(pooled)
        shuffled_gap = abs(median(pooled[:split]) - median(pooled[split:]))
        as_extreme += shuffled_gap >= gap
    return (as_extreme + 1) / (trials + 1)


def compare(projects, driver, outcome, ratings, labels, unit, direction):
    rating_at, outcome_at, size_at = (
        projects.names.index(name) for name in (driver, outcome, "Kloc+")
    )
    groups = ([], [])
    for row in projects.rows:
        rating, total, size = row[rating_at], row[outcome_at], row[size_at]
        if "?" in (rating, total, size) or size <= 0:
            continue
        if rating in ratings[0]:
            groups[0].append((total, total / size))
        elif rating in ratings[1]:
            groups[1].append((total, total / size))

    if min(map(len, groups)) < 2:
        print("Too few complete projects to compare the two groups.")
        return

    rates = []
    for label, group in zip(labels, groups):
        totals, per_size = zip(*group)
        rates.append(list(per_size))
        print(f"  {label} ({len(group)} projects) had a median of "
              f"{median(totals):,.1f} {unit} in total and "
              f"{median(per_size):,.2f} per thousand lines of code.")

    gap = median(rates[0]) - median(rates[1])
    p = shuffle_test(*rates)
    # Use a 5% overall error threshold for the two questions.
    if p >= .025:
        print(f"  NASA93 gives no clear evidence of {direction} {unit} per thousand lines.")
    elif (gap < 0) == (driver == "acap"):
        print(f"  The first group had evidence of {direction} {unit} per thousand lines.")
    else:
        print("  The evidence points in the opposite direction.")
    print(f"  Median rate gap {gap:+.2f} per thousand lines "
          f"(shuffle-test p = {p:.3f}, cutoff 0.025 for each of two questions).")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    projects = ezr.Tbl(ezr.csv(str(path)))

    print("Do projects with top-rated analysts use less effort?")
    compare(projects, "acap", "Effort-", ({"vh"}, {"h", "n"}),
            ("Very high analyst rating", "High or nominal analyst rating"),
            "staff-months", "fewer")

    print("\nDo compressed schedules produce buggier software?")
    compare(projects, "sced", "Defects-", ({"l"}, {"n"}),
            ("Compressed schedule", "Nominal schedule"), "expected defects", "more")

    # NASA93-dem provenance: https://openscience.us/repo/effort/cocomo/nasa93.html
    print("  The defect counts are expert estimates. This file cannot establish "
          "whether compressed projects actually shipped with more bugs.")
    print("\nRates account for size by dividing by lines of code. Other project "
          "differences, such as complexity, could affect these comparisons.")


if __name__ == "__main__":
    main()
