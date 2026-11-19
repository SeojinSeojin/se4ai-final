"""Describe fiber departures and compare churn among similar customers."""

from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import ezr
from demo_marketing_02_guess import neighbor_matches
from demo_marketing_05_blame import show_means
from demo_telco_03_remember import churn_rates


PAYMENTS = {
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
}


def fiber_profile(columns, rows):
    fiber = [row for row in rows if row[columns["internetService"]] == "Fiber_optic"]
    churn = columns["churn"]
    left, stayed = ([row for row in fiber if row[churn] == value]
                    for value in ("Yes", "No"))
    print("What do fiber customers who left tend to have in common?")
    print(f"{len(left):,} of {len(fiber):,} fiber customers left ({len(left)/len(fiber):.1%}).")
    for name, value, label in (
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("onlineSecurity", "No", "No online security"),
        ("techSupport", "No", "No tech support"),
        ("paymentMethod", "Electronic_check", "Paid by electronic check"),
    ):
        at = columns[name]
        departing, remaining = (
            mean(row[at] == value for row in group if row[at] != "?")
            for group in (left, stayed)
        )
        print(f"- {label} — {departing:.1%} of those who left vs {remaining:.1%} of those who stayed.")
    tenure = columns["tenure"]
    left_months, stayed_months = (
        median(row[tenure] for row in group if row[tenure] != "?")
        for group in (left, stayed)
    )
    print(f"- Typical time as a customer was {left_months:g} months for those who "
          f"left versus {stayed_months:g} months for those who stayed.")
    show_means(columns, left, stayed, {"MonthlyCharges-": "Monthly bill in dollars"})


def compare_payments(names, columns, rows):
    payment, churn = columns["paymentMethod"], columns["churn"]
    features = [name for name in names
                if name not in {"customerID", "paymentMethod", "churn"}
                and not name.endswith("X")]
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [columns[name] for name in features if name not in numeric]
    required = [columns[name] for name in features] + [payment]
    groups = defaultdict(lambda: defaultdict(list))
    for number, row in enumerate(rows):
        if all(row[at] != "?" for at in required):
            groups[tuple(row[at] for at in symbolic)][row[payment]].append((number, row))

    print("\nDoes payment method still matter when we compare similar customers?")
    print("Across all customers with a recorded payment method:")
    churn_rates(rows, payment, churn, PAYMENTS)
    print("For each comparison below, we matched electronic-check customers to "
          "customers with the same recorded profile, including the same tenure, "
          "and the closest monthly and total charges. A customer can serve as a match "
          "more than once. Records with missing comparison fields were left out.")
    electronic_total = sum(row[payment] == "Electronic_check" for row in rows)
    differences = []
    for method, label in list(PAYMENTS.items())[1:]:
        pairs = []
        for group in groups.values():
            if group.get("Electronic_check") and group.get(method):
                pairs.extend((row, matches[0][1]) for _, row, matches in
                             neighbor_matches(names, group[method], group["Electronic_check"],
                                              numeric, "churn"))
        if not pairs:
            print(f"- {label} — no comparable records.")
            continue
        electronic, other = (mean(row[churn] == "Yes" for row in side)
                             for side in zip(*pairs))
        difference = 100 * (electronic - other)
        differences.append(difference)
        bill_gaps = [median(abs(a[columns[name]] - b[columns[name]]) for a, b in pairs)
                     for name in numeric]
        print(f"- {label} — {electronic:.1%} left with electronic check vs {other:.1%} "
              f"with this method ({difference:+.1f} percentage points, "
              f"{len(pairs):,} of {electronic_total:,} electronic-check customers matched). "
              f"Typical bill differences were "
              f"${bill_gaps[0]:.2f} per month and ${bill_gaps[1]:.2f} in total.")


    if differences and min(differences) > 0:
        print("Electronic-check customers still left more often in these comparisons, "
              "but the gaps were much smaller than the overall differences.")
    print("These comparisons cover a small share of customers. The records leave open "
          "whether switching payment methods would reduce churn.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    columns = {name: at for at, name in enumerate(names)}
    rows = [[cell if cell != "" else "?" for cell in row]
            for row in source if row[columns["churn"]] in ("Yes", "No")]
    fiber_profile(columns, rows)
    compare_payments(names, columns, rows)


if __name__ == "__main__":
    main()
