"""Check whether analyst capability and schedule pressure predict NASA93 outcomes."""

from math import expm1, log, log1p

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_customers
from demo_telco_07_blame import estimate, within


def compare(projects, field, level, outcome, label, unit, expected, conclusion):
    rows = [row for row in projects if row[field] is not None
            and row[SIZE] is not None and row[SIZE] > 0
            and row[outcome] is not None and row[outcome] >= 0]

    def selected(row):
        return row[field] == level

    count = sum(map(selected, rows))
    print(label)
    if min(count, len(rows) - count) < 2:
        print("  Too few projects with complete records to judge the difference.")
        return

    groups = [rows]
    size = within(groups, lambda row: log(row[SIZE]))
    # Allow zero counts if present, while keeping exact ratios for positive outcomes.
    transform = log1p if any(row[outcome] == 0 for row in rows) else log
    effect, margin = estimate(groups, selected, lambda row: transform(row[outcome]), [size])
    low, high = effect - margin, effect + margin
    measure = f"{unit} plus one" if transform is log1p else unit
    print(f"  Compared {count} projects in the first group with {len(rows) - count} "
          "in the second, accounting for delivered code size.")
    print(f"  Estimated difference in {measure} {expm1(effect):+.1%} "
          f"(approximate 95% confidence interval {expm1(low):+.1%} to {expm1(high):+.1%}).")
    if expected * effect > margin:
        print(f"  {conclusion}")
    elif abs(effect) > margin:
        print("  The observed association runs in the opposite direction.")
    else:
        print("  The range includes zero. These projects leave the direction uncertain.")


def main():
    projects = [row for _, row in read_customers(DATA)]
    print("1. Do projects staffed with top-rated analysts use less effort?")
    compare(projects, "acap", "vh", EFFORT,
            "Very high analyst capability versus all other recorded ratings",
            "staff-months", -1, "Yes, top-rated analyst teams tended to use less effort.")
    print("\n2. Do compressed schedules go with more defects?")
    compare(projects, "sced", "l", DEFECTS,
            "Compressed schedule (low schedule rating) versus nominal schedule",
            "recorded defects", 1, "Yes, compressed schedules tended to go with more defects.")
    print("\nThese historical comparisons account for code size. Other project differences "
          "could explain the results, so they cannot establish cause and effect.")


if __name__ == "__main__":
    main()
