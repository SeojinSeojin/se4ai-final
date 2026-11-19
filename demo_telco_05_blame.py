"""Describe fiber churn and compare payment methods among similar accounts."""

from collections import defaultdict
from statistics import median

import ezr
from demo_telco_01_remember import tenure_band
from demo_telco_03_remember import churn_rate, describe
from demo_telco_04_remember_guess import BILL, DATA


PAYMENT = "paymentMethod"
ELECTRONIC = "Electronic_check"
TOTAL = "TotalCharges-"
LABELS = {
    ELECTRONIC: "Electronic check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
    "Mailed_check": "Mailed check",
}


def describe_fiber(customers):
    fiber = [row for row in customers if row["internetService"] == "Fiber_optic"]
    left, stayed = ([row for row in fiber if row["churn"] == outcome]
                    for outcome in ("Yes", "No"))
    print("1. What do fiber customers who leave have in common?")
    print(f"Among fiber customers, {describe(ezr.adds((r['churn'] for r in fiber), ezr.Sym()))}.")
    print(f"Comparing the {len(left):,} who left with the {len(stayed):,} who stayed:")
    for label, column, value in (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("No tech support", "techSupport", "No"),
        ("No online security", "onlineSecurity", "No"),
        ("Paid by electronic check", PAYMENT, ELECTRONIC),
    ):
        shares = [summary.has.get(value, 0) / summary.n for group in (left, stayed)
                  if (summary := ezr.adds((r[column] for r in group), ezr.Sym())).n]
        if len(shares) == 2:
            print(f"  {label} — {shares[0]:.1%} of those who left vs {shares[1]:.1%} who stayed.")
    for label, column, fmt in (("Time as a customer", "tenure", "{:g} months"),
                               ("Monthly bill", BILL, "${:,.2f}")):
        a, b = (median(r[column] for r in group if r[column] != "?")
                for group in (left, stayed))
        print(f"  Typical {label.lower()} — {fmt.format(a)} vs {fmt.format(b)}.")
    first_year = tenure_band(1)
    early = [ezr.adds((tenure_band(r["tenure"]) for r in group), ezr.Sym())
             for group in (left, stayed)]
    if all(group.n for group in early):
        a, b = (group.has.get(first_year, 0) / group.n for group in early)
        print(f"  {first_year} — {a:.1%} of those who left vs {b:.1%} who stayed.")


def payment_gaps(customers, fields, tenure_width):
    groups = defaultdict(lambda: defaultdict(ezr.Sym))
    for row in customers:
        key = tuple(row[field] for field in fields) + (
            row["tenure"] // tenure_width, row[BILL] // 10, row[TOTAL] // 500,
        )
        ezr.add(groups[key][row[PAYMENT]], row["churn"])

    for method in LABELS:
        if method == ELECTRONIC:
            continue
        pairs = [(group[ELECTRONIC], group[method]) for group in groups.values()
                 if ELECTRONIC in group and method in group]
        electronic_count = sum(a.n for a, _ in pairs)
        peer_count = sum(b.n for _, b in pairs)
        gap = (sum(a.n * (churn_rate(a) - churn_rate(b)) for a, b in pairs)
               / electronic_count if electronic_count else None)
        yield method, electronic_count, peer_count, gap


def describe_payment(customers, header):
    print("\n2. Does payment method influence churn after accounting for other details?")
    print("Electronic check had the highest recorded churn rate overall:")
    for method, label in LABELS.items():
        outcomes = (r["churn"] for r in customers if r[PAYMENT] == method)
        print(f"  {label} — {describe(ezr.adds(outcomes, ezr.Sym()))}")

    fields = [name for name in header if not name.endswith("X") and name not in
              {"customerID", "churn", PAYMENT, "tenure", BILL, TOTAL}]
    complete = [row for row in customers
                if all(row[name] not in ("?", "") for name in (*fields, "tenure", BILL, TOTAL, PAYMENT))]
    print(f"Of {len(complete):,} accounts with complete details, the comparison uses only "
          "groups where both payment methods appear. Accounts match on tenure and every "
          "other recorded detail except account ID, with monthly bills grouped in $10 "
          "bands and total charges in $500 bands.")
    print("Electronic-check churn minus churn for each other method, weighted to the "
          "mix of electronic-check accounts in that comparison:")
    for method, electronic_count, peer_count, gap in payment_gaps(complete, fields, 1):
        label = LABELS[method]
        if gap is None:
            print(f"  vs {label} — no comparable accounts.")
        else:
            print(f"  vs {label} — {gap * 100:+.1f} percentage points "
                  f"({electronic_count:,} electronic-check and {peer_count:,} comparison accounts).")
    broad_gaps = {method: gap for method, _, _, gap in payment_gaps(complete, fields, 6)}
    bank_gap = broad_gaps["Bank_transfer_(automatic)"]
    if bank_gap is not None:
        print(f"Using six-month tenure bands, the gap versus automatic bank transfer "
              f"was {bank_gap * 100:+.1f} points.")
    print("Electronic check may help flag churn risk. With few closely matched accounts "
          "and results that depend on how accounts are matched, the effect of switching "
          "payment methods remains unclear.")


def main():
    source = ezr.csv(DATA)
    header = next(source)
    customers = [dict(zip(header, row)) for row in source]
    customers = [row for row in customers if row["churn"] in ("Yes", "No")]
    describe_fiber(customers)
    describe_payment(customers, header)


if __name__ == "__main__":
    main()
