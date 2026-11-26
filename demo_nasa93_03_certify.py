"""Check two historical NASA93 associations using size-normalized outcomes."""

import csv
from math import exp, expm1, log

from demo_marketing_03_certify import compare
from demo_nasa93_01_remember import DATA


def report(projects, rating, target, reference, outcome, units, labels, question):
    print(question)
    groups = {level: [] for level in target | reference}
    for row in projects:
        level = row[rating].strip()
        size, result = (row[field].strip() for field in ("Kloc+", outcome))
        if level in groups and size not in {"", "?"} and result not in {"", "?"}:
            size, result = float(size), float(result)
            if size > 0 and result > 0:
                groups[level].append(log(result / size))

    first, second = ([value for level in levels for value in groups[level]]
                     for levels in (target, reference))
    if min(len(first), len(second)) < 2:
        print("Too few usable projects to compare the groups.\n")
        return

    a, b, low, high = compare(first, second, comparisons=2)
    if low <= 0 <= high:
        print("The historical data show no clear difference.")
    else:
        direction = "higher" if low > 0 else "lower"
        print(f"The first group had a clearly {direction} historical rate.")
    print(f"  {labels[0]} ({len(first)} projects) averaged {exp(a):.2f} "
          f"{units} per 1,000 lines.")
    print(f"  {labels[1]} ({len(second)} projects) averaged {exp(b):.2f} "
          f"{units} per 1,000 lines.")
    print(f"  Estimated difference {expm1(a - b):+.1%}, with an uncertainty range "
          f"from {expm1(low):+.1%} to {expm1(high):+.1%}.\n")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        projects = list(csv.DictReader(source))

    report(projects, "acap", {"vh"}, {"n", "h"}, "Effort-", "staff-months",
           ("Very high analyst capability", "Nominal or high analyst capability"),
           "Do projects with top-rated analysts take less effort for their size?")
    report(projects, "sced", {"l"}, {"n"}, "Defects-", "recorded defects",
           ("Compressed schedule rating", "Nominal schedule rating"),
           "Do projects with compressed schedules have more defects for their size?")
    print("Rates are geometric averages. The approximate confidence ranges account "
          "for checking both questions together at the 95% level.")
    print("The comparisons use projects with known ratings, positive size and positive "
          "outcomes. Differences in project mix and staffing can affect these historical "
          "comparisons, so the results do not establish cause and effect.")


if __name__ == "__main__":
    main()
