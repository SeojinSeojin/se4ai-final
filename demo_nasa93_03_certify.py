"""Assess analyst capability and schedule pressure in historical NASA projects."""

from demo_marketing_03_certify import compare, split
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, customers


def per_kloc(row, outcome):
    size, value = row[SIZE], row[outcome]
    return value / size if size is not None and size > 0 and value is not None else None


def report(rows, question, driver, ratings, labels, outcome, units, expected_sign):
    print(question)
    groups = split(rows, driver, ratings.__contains__)
    result = compare(groups, lambda row: per_kloc(row, outcome), comparisons=2)
    if result is None:
        print("Too few projects with recorded ratings, code size and outcomes to compare.")
        return

    first, second, low, high, n_first, n_second = result
    print(f"  {labels[0]} averaged {first:.1f} {units} per 1,000 lines "
          f"({n_first} projects).")
    print(f"  {labels[1]} averaged {second:.1f} {units} per 1,000 lines "
          f"({n_second} projects).")
    print(f"  Estimated gap (first group minus second) {first - second:+.1f}, "
          f"with a range of {low:+.1f} to {high:+.1f} {units} per 1,000 lines.")
    if low <= 0 <= high:
        print("  The range includes zero. The records give no clear evidence of a difference.")
    elif (first - second) * expected_sign > 0:
        print("  The historical comparison supports the proposed link.")
    else:
        print("  The historical comparison points in the opposite direction.")


def main():
    rows = [row for _, row in customers(DATA)]
    report(
        rows, "Do projects with top-rated analysts use less effort?",
        "acap", {"vh"}, ("Very-high-rated analysts", "High- or nominal-rated analysts"),
        EFFORT, "staff-months", -1,
    )
    print()
    report(
        rows, "Do projects on compressed schedules have more bugs?",
        "sced", {"vl", "l"}, ("Compressed schedules", "Nominal schedules"),
        DEFECTS, "recorded bugs", 1,
    )
    print("\nThe ranges use an approximate 95% confidence level across both comparisons.")
    print("Dividing by code size puts projects on a common scale. Differences in")
    print("complexity and other project characteristics could still explain the gaps.")


if __name__ == "__main__":
    main()
