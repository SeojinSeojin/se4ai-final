"""Compare churn by phone lines and identify low-priority promotion groups."""

from collections import Counter
from pathlib import Path

import ezr


def churn_rates(rows, group, churn, labels):
    totals = Counter(row[group] for row in rows)
    departures = Counter(row[group] for row in rows if row[churn] == "Yes")
    rates = {}
    for value, label in labels.items():
        total = totals[value]
        if total:
            left = departures[value]
            rates[value] = left / total
            print(f"- {label}: {rates[value]:.1%} left ({left:,} of {total:,}).")
    return rates


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = ezr.Tbl(ezr.csv(str(path)))
    columns = {col.txt: col.at for col in customers.cols.values()}
    lines, monthly, contract, churn = (
        columns[name] for name in ("multipleLines", "MonthlyCharges-", "contract", "churn")
    )
    known = [row for row in customers.rows if row[churn] in ("Yes", "No")]

    print("Are customers with more phone lines less likely to switch?")
    rates = churn_rates(known, lines, churn, {
        "No": "One phone line",
        "Yes": "Multiple phone lines",
        "No_phone_service": "No phone service",
    })
    if "Yes" in rates and "No" in rates:
        gap = 100 * (rates["Yes"] - rates["No"])
        if gap:
            answer, direction = ("No", "higher") if gap > 0 else ("Yes", "lower")
            print(f"{answer}. The observed departure rate was {abs(gap):.1f} percentage "
                  f"points {direction} for customers with multiple lines.")
        else:
            print("The two groups had the same observed departure rate.")
        print("The data groups all customers with multiple lines together. "
              "Other differences between customers may explain the rates.")
    else:
        print("There are too few recorded groups to compare one line with multiple lines.")

    print("\nWhich customers should be lowest priority for retention promotions?")
    billed = [row for row in known if isinstance(row[monthly], (int, float))]
    if not billed:
        print("No customers have both a known monthly bill and churn outcome.")
        return
    charges = sorted(row[monthly] for row in billed)
    cutoff = charges[(len(charges) - 1) // 4]
    low_bill = [row for row in billed if row[monthly] <= cutoff]
    print(f"Low bills are ${cutoff:,.2f} per month or less, roughly the lowest quarter "
          "of recorded bills among customers with a known churn outcome.")
    contracts = {
        "Two_year": "Two-year contract",
        "One_year": "One-year contract",
        "Month_to_month": "Month-to-month contract",
    }
    rates = churn_rates(low_bill, contract, churn, contracts)
    if rates:
        lowest = min(rates.values())
        choices = " or ".join(label.lower() for value, label in contracts.items()
                              if rates.get(value) == lowest)
        print(f"Put customers paying ${cutoff:,.2f} or less on a {choices} last in line "
              f"for promotions. Their group had the lowest observed churn ({lowest:.1%}) "
              "among low-bill contract groups.")
    else:
        print("No low-bill customers have a recorded contract type for comparison.")


if __name__ == "__main__":
    main()
