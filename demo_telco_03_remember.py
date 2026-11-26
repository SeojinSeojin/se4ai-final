"""Summarize observed churn and identify low-priority promotion segments."""

import csv
from collections import Counter, defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY_CHARGES = "MonthlyCharges-"
MIN_SEGMENT_SIZE = 30
MAX_CHURN_RATE = 0.05


def churn_rate(counts):
    return counts["Yes"] / sum(counts.values())


def describe_churn(counts):
    total = sum(counts.values())
    if not total:
        return "no customers with known outcomes"
    return f"{churn_rate(counts):.1%} left ({counts['Yes']:,} of {total:,})"


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))

    by_lines = defaultdict(Counter)
    low_bill_candidates = []
    for row in rows:
        outcome = row["churn"].strip()
        if outcome not in {"Yes", "No"}:
            continue
        by_lines[row["multipleLines"].strip()][outcome] += 1
        monthly_bill = row[MONTHLY_CHARGES].strip()
        if monthly_bill not in {"", "?"}:
            low_bill_candidates.append(
                (float(monthly_bill), row["contract"].strip(),
                 row["internetService"].strip(), outcome)
            )

    print("Are customers with more lines less likely to switch?")
    single = by_lines["No"]
    multiple = by_lines["Yes"]
    if single and multiple:
        if churn_rate(multiple) < churn_rate(single):
            print("Yes. Customers with multiple lines left less often in this dataset.")
        else:
            print("No. Customers with multiple lines did not leave less often in this dataset.")
    else:
        print("There are too few known outcomes to compare the two groups.")
    print(f"  One phone line: {describe_churn(single)}.")
    print(f"  Multiple phone lines: {describe_churn(multiple)}.")
    print(f"  No phone service: {describe_churn(by_lines['No_phone_service'])}.")
    print("These are observed rates. They do not establish the effect of adding a line.")

    print("\nWhich customers are lowest priority for promotions?")
    if not low_bill_candidates:
        print("No customers have both a known monthly bill and a known churn outcome.")
        return

    bills = sorted(bill for bill, _, _, _ in low_bill_candidates)
    cutoff = bills[(len(bills) + 3) // 4 - 1]
    print(f"Low bills are the bottom quarter, including ties at ${cutoff:.2f} per month.")
    print(f"Among those customers, look for contract and internet-service groups with "
          f"at least {MIN_SEGMENT_SIZE} customers and at most {MAX_CHURN_RATE:.0%} churn.")

    by_plan = defaultdict(Counter)
    for bill, contract, internet, outcome in low_bill_candidates:
        if bill <= cutoff and contract not in {"", "?"} and internet not in {"", "?"}:
            by_plan[contract, internet][outcome] += 1

    qualifying = [
        (plan, counts) for plan, counts in by_plan.items()
        if sum(counts.values()) >= MIN_SEGMENT_SIZE and churn_rate(counts) <= MAX_CHURN_RATE
    ]
    if not qualifying:
        print("No groups meet both criteria.")
    for (contract, internet), counts in sorted(qualifying, key=lambda item: churn_rate(item[1])):
        term = contract.replace("_", "-").lower()
        service = "no internet service" if internet == "No" else f"{internet} internet service"
        print(f"  {term.capitalize()} contract and {service}: {describe_churn(counts)}.")


if __name__ == "__main__":
    main()
