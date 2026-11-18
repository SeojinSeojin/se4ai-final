"""Prioritize high-bill accounts and estimate churn from comparable customers."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def tenure_band(months):
    if months == "?":
        return "unknown tenure"
    if months <= 6:
        return "0–6 months"
    if months <= 12:
        return "7–12 months"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    account, tenure, contract, bill, churn = (
        header.index(name)
        for name in ("customerID", "tenure", "contract", "MonthlyCharges-", "churn")
    )
    header[account] += "X"
    header[churn] += "!"
    table = ezr.Tbl([header])
    for row in source:
        ezr.addRow(table, [value if value != "" else "?" for value in row])

    bills = sorted(row[bill] for row in table.rows if row[bill] != "?")
    cutoff = bills[(9 * len(bills) + 9) // 10 - 1]

    def segment(months, agreement, monthly_bill):
        billing_band = (
            "unknown bill" if monthly_bill == "?"
            else "high bill" if monthly_bill >= cutoff
            else "below high-bill cutoff"
        )
        return agreement, tenure_band(months), billing_band

    outcomes = defaultdict(ezr.Sym)
    by_contract_and_tenure = defaultdict(ezr.Sym)
    overall = ezr.Sym()
    for row in table.rows:
        if row[churn] in {"Yes", "No"}:
            key = segment(row[tenure], row[contract], row[bill])
            ezr.add(outcomes[key], row[churn])
            ezr.add(by_contract_and_tenure[key[:2]], row[churn])
            ezr.add(overall, row[churn])

    def estimate(key):
        comparable = f"customers on the same contract type with {key[1]} of tenure"
        groups = (
            (outcomes.get(key), f"{comparable} and in the same monthly bill range"),
            (by_contract_and_tenure.get(key[:2]), comparable),
            (overall, "customers with known outcomes across the dataset"),
        )
        for counts, description in groups:
            if counts and (counts.n >= 20 or counts is overall):
                return counts.has.get("Yes", 0) / counts.n, counts.n, description

    candidates = []
    for row in table.rows:
        if row[churn] == "No" and row[bill] != "?" and row[bill] >= cutoff:
            key = segment(row[tenure], row[contract], row[bill])
            rate, _, _ = estimate(key)
            candidates.append((rate, row[bill], row[account], key))
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))

    print("Which high-paying customers should we contact first?")
    print(f"Start with these five accounts recorded as staying. All pay at least "
          f"${cutoff:,.2f}/month, the cutoff for roughly the top 10% of bills.")
    print("They are ordered by churn rate among similar accounts, then by monthly bill.")
    for rate, monthly_bill, account_id, (agreement, band, _) in candidates[:5]:
        print(f"  {account_id}  ${monthly_bill:,.2f}/month  |  "
              f"{rate:.0%} observed churn  |  {agreement.replace('_', ' ')}, {band}")

    # Replace these example values with the new customer's details.
    example_months, example_contract, example_bill = 1, "Month_to_month", 110.00
    key = segment(example_months, example_contract, example_bill)
    rate, sample_size, reference = estimate(key)
    print("\nHow likely is a new customer to leave in the next year?")
    print(f"Example customer (no profile was supplied) on a "
          f"{example_contract.replace('_', '-').lower()} contract, "
          f"with {example_months} month(s) of service and a ${example_bill:,.2f} monthly bill.")
    print(f"About {rate:.0%} of {sample_size:,} {reference} were recorded as having left.")
    print("The file does not track who leaves within 12 months of a prediction, so "
          "this observed rate is a risk indicator. A next-year probability cannot "
          "be estimated from these records alone.")


if __name__ == "__main__":
    main()
