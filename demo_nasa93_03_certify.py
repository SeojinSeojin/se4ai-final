"""Check two budgeting assumptions against historical NASA software projects."""

import ezr
from demo_marketing_03_certify import compare


def report(rows, question, rating, first_rating, groups, outcome, unit, direction):
    def in_first_group(row):
        value = row[rating]
        return "?" if value == "?" else value == first_rating

    def per_thousand_lines(row):
        size, value = row["Kloc+"], row[outcome]
        return value / size if size != "?" and size > 0 and value != "?" else "?"

    print(question)
    result = compare(rows, in_first_group, per_thousand_lines)
    if result is None:
        print("Too few usable projects to compare the groups.\n")
        return

    first, other, low, high, n_first, n_other = result
    print(f"  {groups[0]} ({n_first} projects) averaged {first:.1f} {unit} per 1,000 lines.")
    print(f"  {groups[1]} ({n_other} projects) averaged {other:.1f} {unit} per 1,000 lines.")
    print(f"  Estimated gap {first - other:+.1f} {unit} per 1,000 lines "
          f"(approximate 95% confidence interval {low:+.1f} to {high:+.1f}).")
    if low <= 0 <= high:
        print("  The range includes zero. The historical data leave the difference unclear.")
    else:
        observed = "fewer" if high < 0 else "more"
        verdict = "Yes" if observed == direction else "The data point the other way"
        print(f"  {verdict}. The first group averaged {observed} {unit} per 1,000 lines.")
    print()


def main():
    source = ezr.csv("data/nasa93dem.csv")
    header = next(source)
    rows = [dict(zip(header, row)) for row in source]

    report(rows, "1. Did projects with top-rated analysts take less effort?",
           "acap", "vh", ("Very-high analyst capability", "Other analyst ratings"),
           "Effort-", "staff-months", "fewer")
    report([row for row in rows if row["sced"] in ("l", "n")],
           "2. Did projects with squeezed schedules have more defects?",
           "sced", "l", ("Squeezed schedule (low rating)", "Nominal schedule"),
           "Defects-", "defects", "more")
    print("Rates account for how much code each project delivered. These historical "
          "comparisons leave open whether staffing or schedule choices caused any difference.")


if __name__ == "__main__":
    main()
