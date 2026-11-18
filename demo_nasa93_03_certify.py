"""Check two claims about effort and defects in the NASA93 project data."""

from pathlib import Path
from statistics import median

import ezr


def compare(columns, driver, ratings, outcome, labels, unit, expected):
    print(f"  {labels[0].capitalize()} vs. {labels[1]}.")
    totals = ([], [])
    rates = ([], [])
    for rating, value, size in zip(columns[driver], columns[outcome], columns["Kloc+"]):
        if rating not in ratings or "?" in (value, size) or size <= 0:
            continue
        group = ratings[rating]
        totals[group].append(value)
        rates[group].append(value / size)

    print(f"  Usable projects in each group: {len(rates[0])} vs. {len(rates[1])}.")
    if min(map(len, rates)) < 2:
        print("  Too few projects to assess the claim.")
        return

    print(f"  Median total {unit}: {median(totals[0]):,.1f} vs. {median(totals[1]):,.1f}.")
    first, second = map(median, rates)
    print(f"  Median {unit} per 1,000 lines of code: {first:,.2f} vs. {second:,.2f}.")
    if ezr.same(*rates) or first == second:
        print(f"  No clear evidence of {expected} per 1,000 lines.")
    else:
        direction = "lower" if first < second else "higher"
        print(f"  The first group had {direction} median {unit} per 1,000 lines, "
              "and the group comparison flagged a difference.")


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    columns = dict(zip(table.names, zip(*table.rows)))

    print("Do projects with top-rated analysts need less effort?")
    compare(columns, "acap", {"vh": 0, "h": 1, "n": 1}, "Effort-",
            ("very-high-rated analysts", "high- or nominal-rated analysts"),
            "staff-months", "effort savings")

    print("\nDo tighter schedules produce buggier software?")
    compare(columns, "sced", {"l": 0, "n": 1}, "Defects-",
            ("compressed schedules", "nominal schedules"), "defects", "more defects")

    print("\nThe comparisons use only projects with the relevant rating, outcome, and "
          "positive code size.")
    print("The check compares how the per-line figures are distributed across groups. "
          "Dividing by code size gives a rough size adjustment.")
    print("These comparisons leave other project differences, such as complexity, "
          "unaccounted for and cannot establish cause and effect.")


if __name__ == "__main__":
    main()
