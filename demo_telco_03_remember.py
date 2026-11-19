"""Compare churn by phone lines and identify low-priority promotion groups."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import quantiles

import ezr
from demo_telco_01_remember import label


def print_rates(groups):
    for name, outcomes in groups:
        left = outcomes["Yes"]
        total = sum(outcomes.values())
        if total:
            print(f"- {name} — {left / total:.1%} left ({left:,} of {total:,}).")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(source))}
    lines, churn, monthly, contract = (
        columns[name] for name in ("multipleLines", "churn", "MonthlyCharges-", "contract")
    )
    rows = [row for row in source if row[churn] in ("Yes", "No")]

    print("Are customers with more phone lines less likely to leave?")
    by_lines = defaultdict(Counter)
    for row in rows:
        by_lines[row[lines]][row[churn]] += 1
    print_rates((name, by_lines[value]) for value, name in (
        ("Yes", "Multiple phone lines"), ("No", "One phone line"),
        ("No_phone_service", "No phone service"),
    ))
    multiple, single = by_lines["Yes"], by_lines["No"]
    if multiple and single:
        difference = multiple["Yes"] / sum(multiple.values()) - single["Yes"] / sum(single.values())
        if difference > 0:
            print(f"No. Customers with multiple lines left {difference * 100:.1f} "
                  "percentage points more often in this dataset.")
        elif difference < 0:
            print(f"Yes. Customers with multiple lines left {-difference * 100:.1f} "
                  "percentage points less often in this dataset.")
        else:
            print("Both groups left at the same rate.")
    else:
        print("The comparison needs known churn outcomes for both phone-line groups.")

    print("\nWhich low-paying customers are the lowest priority for promotions?")
    billed = [row for row in rows if row[monthly] != "?"]
    if not billed:
        print("No customers have both a known monthly bill and a known churn outcome.")
        return

    cutoff = quantiles([row[monthly] for row in billed], n=4, method="inclusive")[0]
    print(f"Low-paying means a monthly bill at or below ${cutoff:,.2f}, "
          "the bottom-quarter cutoff.")
    by_contract = defaultdict(Counter)
    for row in billed:
        if row[monthly] <= cutoff and row[contract] != "?":
            by_contract[row[contract]][row[churn]] += 1

    if not by_contract:
        print("No low-paying customers have a known contract type.")
        return
    ranked = sorted(by_contract, key=lambda value:
                    by_contract[value]["Yes"] / sum(by_contract[value].values()))
    print_rates((f"{label(value).capitalize()} contract", by_contract[value]) for value in ranked)
    print(f"Put low-paying customers with a {label(ranked[0]).lower()} contract "
          "last on the promotion list. They had the lowest observed departure rate "
          "among low-paying customers.")


if __name__ == "__main__":
    main()
