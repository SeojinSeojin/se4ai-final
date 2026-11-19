"""Compare recorded churn by phone lines and by contract for low bills."""

from collections import defaultdict

import ezr
from demo_telco_01_remember import DATA


def report(label, churn):
    rate = ezr.mid(churn)
    print(f"  {label} — {rate:.1%} ({round(rate * churn.n):,} of {churn.n:,} left)")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    customers = [dict(zip(header, row)) for row in source]

    print("Are customers with more phone lines less likely to switch?")
    lines = defaultdict(ezr.Num)
    for row in customers:
        if row["churn"] in ("Yes", "No") and row["multipleLines"] != "?":
            ezr.add(lines[row["multipleLines"]], row["churn"] == "Yes")

    for group, label in (
        ("No", "One phone line"),
        ("Yes", "Multiple phone lines"),
        ("No_phone_service", "No phone service"),
    ):
        if group in lines:
            report(label, lines[group])

    if "Yes" in lines and "No" in lines:
        gap = ezr.mid(lines["Yes"]) - ezr.mid(lines["No"])
        if gap:
            answer = ("No. Customers with multiple lines left more often"
                      if gap > 0 else "Yes. Customers with multiple lines left less often")
            print(f"{answer} by {abs(gap) * 100:.1f} percentage points in this snapshot.")
        else:
            print("Customers with one line and multiple lines left at the same rate.")
    else:
        print("There are too few recorded line groups to compare.")
    print("The data records who left and whether they had multiple lines.")

    print("\nWhich low-paying customers are the lowest priority for promotions?")
    charges = "MonthlyCharges-"
    bills = sorted(row[charges] for row in customers if row[charges] != "?")
    if not bills:
        print("No monthly bills were recorded.")
        return
    cutoff = bills[(len(bills) - 1) // 4]
    print(f"Low-paying means a monthly bill of ${cutoff:,.2f} or less "
          "(the lowest quarter of recorded bills, including ties).")

    contracts = defaultdict(ezr.Num)
    for row in customers:
        if (row[charges] != "?" and row[charges] <= cutoff
                and row["contract"] != "?" and row["churn"] in ("Yes", "No")):
            ezr.add(contracts[row["contract"]], row["churn"] == "Yes")

    if not contracts:
        print("No low-paying customers have both a recorded contract and churn status.")
        return
    ranked = sorted(contracts, key=lambda group: (ezr.mid(contracts[group]), -contracts[group].n))
    for group in ranked:
        report(group.replace("_", "-") + " contracts", contracts[group])
    best = ranked[0].replace("_", "-").lower()
    print(f"Give low-paying customers on {best} contracts the lowest promotion priority. "
          "They had the lowest observed churn among low-paying customers.")


if __name__ == "__main__":
    main()
