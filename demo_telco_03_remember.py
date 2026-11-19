"""Compare churn by phone lines and identify low-priority promotion groups."""

from collections import defaultdict

import ezr


def churn_rate(group):
    return group.has.get("Yes", 0) / group.n


def describe(group):
    return f"{churn_rate(group):.1%} ({group.has.get('Yes', 0):,} of {group.n:,} left)"


def main():
    source = ezr.csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    header = next(source)
    by_lines = defaultdict(ezr.Sym)
    by_contract = defaultdict(ezr.Sym)
    low_bill = 30

    for values in source:
        row = dict(zip(header, values))
        outcome = row["churn"]
        if outcome not in ("Yes", "No"):
            continue
        ezr.add(by_lines[row["multipleLines"]], outcome)
        bill = row["MonthlyCharges-"]
        if bill != "?" and bill <= low_bill and row["contract"] != "?":
            ezr.add(by_contract[row["contract"]], outcome)

    print("1. Are customers with more phone lines less likely to leave?")
    for key, label in [
        ("No", "One phone line"),
        ("Yes", "Multiple phone lines"),
        ("No_phone_service", "No phone service"),
    ]:
        group = by_lines[key]
        if group.n:
            print(f"  {label} — {describe(group)}")
    one, multiple = by_lines["No"], by_lines["Yes"]
    if one.n and multiple.n:
        difference = 100 * (churn_rate(multiple) - churn_rate(one))
        if difference:
            answer = "Yes" if difference < 0 else "No"
            direction = "lower" if difference < 0 else "higher"
            print(f"  {answer}. The observed rate with multiple lines was "
                  f"{abs(difference):.1f} percentage points {direction}.")
        else:
            print("  The two groups had the same observed rate.")
    else:
        print("  Both phone-line groups need known outcomes for a comparison.")

    print("\n2. Which low-paying customers are lowest priority for promotions?")
    print(f"  Among customers paying ${low_bill} or less per month:")
    ranked = sorted(by_contract, key=lambda contract: churn_rate(by_contract[contract]))
    for contract in ranked:
        print(f"  {contract.replace('_', '-').capitalize()} contracts — "
              f"{describe(by_contract[contract])}")
    if ranked:
        lowest = ranked[0].replace("_", "-").lower()
        print(f"  Give the lowest priority to customers on {lowest} contracts "
              f"who pay ${low_bill} or less per month. They had the lowest observed "
              "rate among these contract groups.")
    else:
        print("  No customers had a known contract, bill and churn outcome in this range.")


if __name__ == "__main__":
    main()
