"""Compare effort and defect rates for historical NASA software projects."""

from statistics import NormalDist

from demo_marketing_01_remember import read_moot
from demo_marketing_03_certify import compare
from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE


def report(rows, question, rating, levels, labels, outcome, unit, finding):
    print(question)
    groups = ([], [])
    for row in rows:
        level = (row[rating] or "").strip()
        size = row[SIZE]
        if level in levels and size is not None and size > 0 and row[outcome] is not None:
            group = 0 if level == levels[0] else 1
            groups[group].append({"rate": row[outcome] / size})

    result = compare(groups, "rate", NormalDist().inv_cdf(0.975))
    if result is None:
        print("Too few projects with complete records to draw a conclusion.")
        return

    first, second, low, high, counts = result
    print(f"Average {unit} per 1,000 lines of code")
    for label, average, count in zip(labels, (first, second), counts):
        print(f"  {label} ({count} projects) averaged {average:.2f}.")
    print(f"First group minus second, in the same units: {first - second:+.2f} "
          f"(approximate 95% confidence interval {low:+.2f} to {high:+.2f}).")
    if low <= 0 <= high:
        print(f"No clear evidence that {finding}. The range includes no difference.")
    else:
        direction = "higher" if low > 0 else "lower"
        print(f"The first group had a {direction} rate in these records.")


def main():
    rows = [row for _, row in read_moot(DATA)]
    report(rows, "Did projects with top-rated analysts take less effort?",
           "acap", ("vh", "h", "n"), ("Very high analyst rating", "High or nominal rating"),
           EFFORT, "staff-months", "projects with top-rated analysts took less effort per 1,000 lines")
    print()
    report(rows, "Did compressed schedules come with more bugs?",
           "sced", ("l", "n"), ("Compressed schedule", "Nominal schedule"),
           BUGS, "defects", "compressed schedules came with more defects per 1,000 lines")
    print("\nThese are comparisons of historical projects. Differences in complexity "
          "and other project conditions could affect the results.")


if __name__ == "__main__":
    main()
