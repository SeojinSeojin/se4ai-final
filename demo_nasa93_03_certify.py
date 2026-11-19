"""Compare NASA93 project outcomes at a common project size."""

from math import exp, log
from pathlib import Path
from random import Random
from statistics import mean, median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"


def log_outcome_ratio(exposed, reference):
    """Fit log(outcome) to log(size) and a group indicator."""
    # Center each group separately to estimate a common within-group size slope.
    exposed_x, exposed_y = map(mean, zip(*exposed))
    reference_x, reference_y = map(mean, zip(*reference))
    centered = [
        (x - avg_x, y - avg_y)
        for group, avg_x, avg_y in (
            (exposed, exposed_x, exposed_y),
            (reference, reference_x, reference_y),
        )
        for x, y in group
    ]
    slope = sum(x * y for x, y in centered) / sum(x * x for x, _ in centered)
    return (exposed_y - reference_y) - slope * (exposed_x - reference_x)


def compare(table, question, rating, exposed_ratings, reference_ratings,
            outcome, exposed_label, reference_label, units, expected_sign):
    print(question)
    rating_col = table.names.index(rating)
    size_col = table.names.index("Kloc+")
    outcome_col = table.names.index(outcome)
    groups = ([], [])
    for row in table.rows:
        level, size, value = (row[i] for i in (rating_col, size_col, outcome_col))
        if "?" in (level, size, value):
            continue
        if level in exposed_ratings:
            groups[0].append((size, value))
        elif level in reference_ratings:
            groups[1].append((size, value))

    for label, group in zip((exposed_label, reference_label), groups):
        print(f"  {label}: {len(group)} projects, "
              f"median {median(value for _, value in group):,.1f} {units}.")

    exposed, reference = [[(log(size), log(value)) for size, value in group]
                          for group in groups]
    estimate = log_outcome_ratio(exposed, reference)
    # Resample whole projects within each comparison group.
    rng = Random(93)
    draws = [
        log_outcome_ratio(rng.choices(exposed, k=len(exposed)),
                          rng.choices(reference, k=len(reference)))
        for _ in range(10_000)
    ]
    limits = quantiles(draws, n=100, method="inclusive")
    lower, upper = limits[1], limits[96]

    def pct(log_ratio):
        return f"{100 * (exp(log_ratio) - 1):+.0f}%"

    print(f"  At the same software size, estimated difference in {units} "
          f"for {exposed_label.lower()}: {pct(estimate)} "
          f"(95% interval {pct(lower)} to {pct(upper)}), "
          f"relative to {reference_label.lower()}.")
    if lower <= 0 <= upper:
        print("  Inconclusive. The data allow for both lower and higher outcomes.")
    elif estimate * expected_sign > 0:
        print("  Yes, the records show the expected association after accounting for size.")
    else:
        print("  The records show an association in the opposite direction after accounting for size.")
    print()


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    print(f"NASA93 project records ({len(table.rows)} projects)\n")
    compare(table, "Do projects with top-rated analysts need less effort?",
            "acap", {"vh"}, {"h", "n"}, "Effort-",
            "Very-high analyst rating", "High or nominal analyst rating",
            "staff-months", -1)
    compare(table, "Do projects on squeezed schedules have more defects?",
            "sced", {"l"}, {"n"}, "Defects-",
            "Squeezed schedule (low rating)", "Nominal schedule",
            "recorded defects", 1)
    print("The intervals come from resampling projects within each group. "
          "These historical comparisons account for lines of code. Other "
          "project differences may explain the associations, so the estimates "
          "cannot establish the effect of changing staffing or schedules.")


if __name__ == "__main__":
    main()
