"""Check two claims about effort and defects in the NASA93 project records."""

from math import log, sqrt
from pathlib import Path
from statistics import median

import ezr


# Two questions, each checked with project totals and rates per KLOC.
KS_CRITICAL = sqrt(log(2 * 4 / 0.05) / 2)


def compare(rows, columns, driver, rating, baseline, outcome, units, direction):
    group, measure, size = (columns[name] for name in (driver, outcome, "Kloc+"))
    selected, reference = [], []
    for row in rows:
        value, kloc = row[measure], row[size]
        if row[group] in {rating, *baseline} and "?" not in (value, kloc) and kloc > 0:
            (selected if row[group] == rating else reference).append((value, value / kloc))

    if not selected or not reference:
        print("Too few complete records to compare the two groups.")
        return

    print(f"{len(selected)} projects in the first group and {len(reference)} in the comparison group.")
    supported = False
    for index, label in enumerate((units, f"{units} per 1,000 lines of delivered code")):
        first, second = (sorted(pair[index] for pair in group)
                         for group in (selected, reference))
        a, b = median(first), median(second)
        clear = not ezr.ks(first, second, a=KS_CRITICAL)
        evidence = "clear distribution difference" if clear else "no clear distribution difference"
        print(f"  Median {label} — {a:,.2f} vs {b:,.2f} ({evidence}).")
        if index == 1:
            supported = clear and direction * (a - b) > 0

    if supported:
        print("The comparison per 1,000 lines supports the claim in these records.")
    else:
        print("The comparison per 1,000 lines gives no clear evidence for the claim.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(source))}
    rows = list(source)

    print("Do projects with top-rated analysts need less effort?")
    print("Very high analyst capability vs high or nominal capability.")
    compare(rows, columns, "acap", "vh", {"h", "n"}, "Effort-", "staff-months", -1)

    print("\nDo projects on compressed schedules have more defects?")
    print("Low schedule rating (treated as compressed) vs nominal schedule rating.")
    compare(rows, columns, "sced", "l", {"n"}, "Defects-", "defects", 1)

    print("\nBoth figures in each comparison use projects with a recorded outcome and positive code size.")
    print("The four distribution tests use a combined 5% significance threshold.")
    print("These historical comparisons cannot establish cause and effect. "
          "The rates account for delivered code size by division. "
          "Other project differences, such as complexity, may influence the results.")


if __name__ == "__main__":
    main()
