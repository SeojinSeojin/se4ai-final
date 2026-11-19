"""Compare analyst capability and schedule pressure in the NASA project records."""

from pathlib import Path
from statistics import median

import ezr
from demo_marketing_03_certify import compare


def report(table, factor, rating, outcome, labels, unit, direction):
    factor_at, outcome_at, size_at = map(table.names.index, (factor, outcome, "Kloc+"))

    def in_group(row):
        return None if row[factor_at] == "?" else row[factor_at] == rating

    selected, others = compare(table.rows, in_group, outcome_at)
    sized = [row for row in table.rows
             if row[size_at] != "?" and row[size_at] > 0 and row[outcome_at] != "?"]
    rates = [(row[factor_at], row[outcome_at] / row[size_at]) for row in sized]
    rate_selected, rate_others = compare(
        rates, lambda row: None if row[0] == "?" else row[0] == rating, 1)

    for label, values in zip(labels, (selected, others)):
        if values:
            print(f"  {label} ({len(values)} projects) had a median of "
                  f"{median(values):,.1f} {unit}.")
    if min(len(rate_selected), len(rate_others)) < 2:
        print("Too few projects have known ratings, outcomes, and positive size for comparison.")
        return

    first, second = median(rate_selected), median(rate_others)
    print(f"  Per thousand lines of code, the medians were {first:,.2f} vs "
          f"{second:,.2f} {unit} ({len(rate_selected)} vs {len(rate_others)} projects).")
    if ezr.same(rate_selected, rate_others):
        print(f"  The historical records give no clear evidence of {direction} "
              "on a per-thousand-lines basis.")
    else:
        print("  The per-thousand-lines distributions differ under the ezr comparison.")
        print(f"  The medians above show whether the typical result supports {direction}.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))

    print("Do projects with top-rated analysts need less effort?")
    report(table, "acap", "vh", "Effort-",
           ("Very high analyst capability", "High or nominal analyst capability"),
           "staff-months", "lower effort with very high analyst capability")

    print("\nDoes squeezing the schedule lead to more defects?")
    report(table, "sced", "l", "Defects-",
           ("Compressed schedule", "Nominal schedule"),
           "defects", "more defects with a compressed schedule")

    print("\nThe comparisons use recorded ratings and outcomes. The per-thousand-lines")
    print("check uses ezr's rank and distribution comparisons and accounts for size")
    print("by dividing by lines of code. Other project differences can still affect")
    print("these historical comparisons, so they cannot establish cause and effect.")


if __name__ == "__main__":
    main()
