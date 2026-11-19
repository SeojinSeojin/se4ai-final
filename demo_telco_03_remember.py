"""Compare churn by phone line count and identify low-priority promotion groups."""

from collections import defaultdict

import ezr

from demo_telco_01_remember import DATA, MIN_GROUP


LOW_BILL = 30
LOW_CHURN = 0.05


def churn_rate(outcomes):
    return sum(outcomes) / len(outcomes)


def describe(label, outcomes):
    print(f"  {label} — {churn_rate(outcomes):.1%} left "
          f"({sum(outcomes):,} of {len(outcomes):,})")


def main():
    source = ezr.csv(str(DATA))
    columns = {name: index for index, name in enumerate(next(source))}
    lines = defaultdict(list)
    low_bills = defaultdict(list)
    for row in source:
        churn = row[columns["churn"]]
        if churn not in ("Yes", "No"):
            continue
        left = churn == "Yes"
        lines[row[columns["multipleLines"]]].append(left)
        bill = row[columns["MonthlyCharges-"]]
        contract = row[columns["contract"]]
        if bill != "?" and bill <= LOW_BILL and contract != "?":
            low_bills[contract].append(left)

    print("Are customers with more phone lines less likely to leave?")
    for key, label in (("No", "One phone line"), ("Yes", "Multiple phone lines"),
                       ("No_phone_service", "No phone service")):
        if lines[key]:
            describe(label, lines[key])
    if lines["Yes"] and lines["No"]:
        gap = 100 * (churn_rate(lines["Yes"]) - churn_rate(lines["No"]))
        if gap:
            answer = "No" if gap > 0 else "Yes"
            direction = "higher" if gap > 0 else "lower"
            print(f"{answer}. In these records, churn was {abs(gap):.1f} percentage points "
                  f"{direction} for customers with multiple lines than for those with one.")
        else:
            print("No. Both groups had the same churn rate.")
    else:
        print("There are too few recorded line groups to compare churn.")

    print("\nWhich customers are the lowest priority for retention promotions?")
    print(f"Among customers paying ${LOW_BILL}/month or less, look for contract groups "
          f"with at least {MIN_GROUP} recorded outcomes and churn of {LOW_CHURN:.0%} or less.")
    qualifying = sorted(
        (contract for contract, outcomes in low_bills.items()
         if len(outcomes) >= MIN_GROUP and churn_rate(outcomes) <= LOW_CHURN),
        key=lambda contract: churn_rate(low_bills[contract]),
    )
    for contract in qualifying:
        describe(f"{contract.replace('_', '-').capitalize()} contracts", low_bills[contract])
    if qualifying:
        first = qualifying[0].replace("_", "-")
        print(f"Put customers paying ${LOW_BILL}/month or less on {first} contracts "
              "at the bottom of the retention promotion list. "
              "They had the lowest observed churn among the qualifying groups.")
    else:
        print("No contract group met both criteria.")


if __name__ == "__main__":
    main()
