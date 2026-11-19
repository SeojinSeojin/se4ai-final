"""Check whether analyst ratings and schedule pressure predict better outcomes."""

from statistics import median

import ezr
from demo_marketing_03_certify import values


def compare(projects, factor, groups, outcome, unit):
    rating, result, size = map(projects.names.index, (factor, outcome, "Kloc+"))
    rates = []
    for ratings, label in groups:
        rows = [
            row for row in projects.rows
            if row[rating] in ratings and row[result] != "?"
            and row[size] != "?" and row[size] > 0
        ]
        per_kloc = sorted(row[result] / row[size] for row in rows)
        rates.append(per_kloc)
        print(f"  {label} ({len(rows)} projects): median {median(values(rows, result)):,.1f} "
              f"{unit} total, {median(per_kloc):,.2f} per 1,000 lines of code.")
    if ezr.ks(*rates):
        print("  The per-size results show no clear difference in a 95% statistical check.")
    else:
        print("  The per-size results differ in a 95% statistical check.")


def main():
    projects = ezr.Tbl(ezr.csv("data/nasa93dem.csv"))
    print("Do projects with top-rated analysts take less effort?")
    print("This history gives no clear evidence of an effort saving.")
    compare(projects, "acap",
            [(("vh",), "Very high analyst rating"), (("h", "n"), "High or nominal rating")],
            "Effort-", "staff-months")

    print("\nDo squeezed schedules produce buggier software?")
    print("This history gives no clear evidence of more defects for the amount of code delivered.")
    compare(projects, "sced",
            [(("l",), "Compressed schedule"), (("n",), "Nominal schedule")],
            "Defects-", "defects")

    print("\nThese comparisons use historical projects and account for size by reporting "
          "outcomes per 1,000 lines of code. Other project differences could affect both results.")


if __name__ == "__main__":
    main()
