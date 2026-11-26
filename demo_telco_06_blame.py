"""Compare long-tenure customers and estimate paperless billing churn gaps."""

import csv
from math import sqrt
from statistics import NormalDist, mean, median

from demo_marketing_01_remember import number
from demo_telco_01_remember import DATA, MISSING
from demo_telco_03_remember import churn_rates, show_rate
from demo_telco_04_remember_guess import BILL, monthly_bill
from demo_telco_05_blame import design, factor, solve


PAPERLESS = "paperlessBilling"


def long_tenure(customers):
    left, peers, longer = [], [], []
    for row in customers:
        months = number(row, "tenure")
        if months is None or months < 36:
            continue
        if months < 60:
            (left if row["churn"] == "Yes" else peers).append(row)
        elif row["churn"] == "No":
            longer.append(row)

    print("What separates customers who leave after several years from those who stay longer?")
    print(f"Comparing {len(left):,} who left at 36–59 months with {len(longer):,} "
          f"still active at 60+ months and {len(peers):,} still active at 36–59 months.")
    groups = left, longer, peers
    for field, value, description in (
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("internetService", "Fiber_optic", "Fiber internet"),
        ("techSupport", "Yes", "Subscribed to tech support"),
        ("paymentMethod", "Electronic_check", "Paid by electronic check"),
    ):
        shares = [mean(row[field] == value for row in group if row[field] not in MISSING)
                  for group in groups]
        print(f"- {description} — {shares[0]:.1%} vs. {shares[1]:.1%} vs. {shares[2]:.1%}.")
    bills = [median(bill for row in group if (bill := monthly_bill(row)) is not None)
             for group in groups]
    print(f"- Median monthly bill — ${bills[0]:.2f} vs. ${bills[1]:.2f} vs. ${bills[2]:.2f}.")
    print("Month-to-month contracts are more common among leavers even in the same "
          "tenure band. This gives John a group to prioritize for a small retention trial.")


def adjusted_gap(customers, demographic):
    fields = [PAPERLESS, "TenureMonths", "contract", "internetService", "paymentMethod",
              BILL, "gender", "SeniorCitizen", "partner", "dependents"]
    fields.remove(demographic)
    complete = [dict(row, TenureMonths=row["tenure"]) for row in customers
                if row[PAPERLESS] in {"Yes", "No"}]
    complete = [row for row in complete if all(row[field] not in MISSING for field in fields)]
    columns, _ = design(complete, fields)
    lower = factor(columns)
    outcomes = [int(row["churn"] == "Yes") for row in complete]
    coefficients = solve(lower, [sum(x * y for x, y in zip(col, outcomes)) for col in columns])
    # Paperless Yes is the first column after the intercept, with No as the baseline.
    weights = solve(lower, [int(i == 1) for i in range(len(columns))])
    error = sqrt(sum(
        ((y - sum(x * b for x, b in zip(row, coefficients)))
         * sum(x * w for x, w in zip(row, weights))) ** 2
        for y, row in zip(outcomes, zip(*columns))
    ))
    return coefficients[1], error


def paperless_comparison(customers):
    print("\nIs paperless billing linked to higher churn in high-risk demographics?")
    overall = mean(row["churn"] == "Yes" for row in customers)
    print(f"Overall churn was {overall:.1%}. High-risk groups here had churn at least "
          "3 percentage points above that rate, screening age, gender and household status.")
    demographics = (
        ("SeniorCitizen", {"0": "Non-seniors", "1": "Seniors"}),
        ("gender", {"Female": "Women", "Male": "Men"}),
        ("partner", {"Yes": "Customers with a partner", "No": "Customers without a partner"}),
        ("dependents", {"Yes": "Customers with dependents", "No": "Customers without dependents"}),
    )
    # Account for screening all demographic levels in the same snapshot.
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * sum(len(names) for _, names in demographics)))
    print("Groups overlap. Adjusted gaps account for tenure, contract, internet service, "
          "payment method, monthly bill and the other demographics.")
    clear = []
    for field, names in demographics:
        rates = churn_rates(customers, field)
        for value, name in names.items():
            if value not in rates or rates[value][0] < overall + 0.03:
                continue
            group = [row for row in customers if row[field] == value]
            print(f"{name} ({rates[value][0]:.1%} overall churn)")
            billing = churn_rates(group, PAPERLESS)
            show_rate("Paperless billing", billing["Yes"])
            show_rate("Paper bills", billing["No"])
            gap, error = adjusted_gap(group, field)
            margin = critical * error
            print(f"- Adjusted gap — {100 * gap:+.1f} percentage points "
                  f"(95% confidence interval across comparisons "
                  f"{100 * (gap - margin):+.2f} to {100 * (gap + margin):+.2f}).")
            if gap > margin:
                clear.append(name.lower())
    if clear:
        print("Groups with a clear increase after adjustment — " + "; ".join(clear) + ".")
    else:
        print("After adjustment, the data did not show a clear increase in any group.")
    print("These billing comparisons come from a snapshot. A test would be needed "
          "to learn whether changing how customers receive bills would reduce churn.")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [{field: value.strip() for field, value in row.items()}
                     for row in csv.DictReader(source) if row["churn"].strip() in {"Yes", "No"}]
    long_tenure(customers)
    paperless_comparison(customers)


if __name__ == "__main__":
    main()
