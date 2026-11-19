"""Check two proposed staffing and scheduling patterns in NASA93."""

from pathlib import Path
from statistics import median

import ezr
from demo_nasa93_02_guess import OUTCOMES


def compare(table, rating, top, reference, outcome, question, labels, units, direction):
    print(question)
    rating_at, outcome_at, size_at = (
        table.names.index(name) for name in (rating, outcome, "Kloc+")
    )
    groups = ([], [])
    for row in table.rows:
        level, value, size = row[rating_at], row[outcome_at], row[size_at]
        if value == "?" or size == "?" or size <= 0:
            continue
        if level == top:
            groups[0].append((value, value / size))
        elif level in reference:
            groups[1].append((value, value / size))

    if any(len(group) < 2 for group in groups):
        print("  Too few usable projects in one or both groups to compare.")
        return

    rates = []
    for label, group in zip(labels, groups):
        totals, per_kloc = zip(*group)
        rates.append(sorted(per_kloc))
        print(f"  {label} ({len(group)} projects) had a median of "
              f"{median(totals):,.1f} {units} total and "
              f"{median(per_kloc):,.2f} per thousand lines of code.")

    first, second = rates
    if ezr.ks(first, second):
        print(f"  The data give no clear evidence of {direction} after scaling for code size.")
    elif ezr.cliffs(first, second):
        print("  The rates differed statistically, but the overall difference was small.")
    elif (median(first) - median(second)) * (1 if direction == "more defects" else -1) > 0:
        print(f"  The historical comparison supports {direction} per thousand lines of code.")
    else:
        print(f"  A difference stood out, but the medians did not support {direction}.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    effort, defects = OUTCOMES
    compare(table, "acap", "vh", {"h", "n", "l", "vl"}, effort,
            "Do projects with top-rated analysts need less effort?",
            ("Very high analyst capability", "Lower analyst capability ratings"),
            "staff-months", "less effort")
    print()
    compare(table, "sced", "l", {"n"}, defects,
            "Do compressed schedules produce buggier software?",
            ("Compressed schedule (low rating)", "Nominal schedule"),
            "recorded defects", "more defects")
    print("\nThe checks compare rates using a 5% statistical threshold and a "
          "minimum effect size. Dividing by code size gives a per-unit comparison. "
          "Other differences between projects could still explain the results.")


if __name__ == "__main__":
    main()
