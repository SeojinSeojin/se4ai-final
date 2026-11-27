"""Compare long-tenure customers and examine paperless billing and churn."""

from math import sqrt
from statistics import mean

from demo_marketing_03_certify import split
from demo_telco_01_remember import DATA, customers, summarize
from demo_telco_02_remember import MONTHLY
from demo_telco_05_blame import PAYMENT, basis_for, dot, residual

BILLING = "paperlessBilling"
CONTROLS = (
    "SeniorCitizen", "gender", "partner", "dependents", "tenure",
    "contract", "internetService", PAYMENT, MONTHLY,
)


def left(row):
    return row["churn"] == "Yes"


def describe_long_tenure(rows):
    departed = [row for row in rows if left(row) and 36 <= row["tenure"] < 60]
    stayed = [row for row in rows if not left(row) and row["tenure"] >= 60]
    peers = [row for row in rows if not left(row) and 36 <= row["tenure"] < 60]
    groups = (departed, stayed, peers)

    print("1. What separates customers who leave after several years?")
    print(f"Compare {len(departed):,} who left after 3 to under 5 years with "
          f"{len(stayed):,} who stayed for 5 years or more.")
    print(f"The last column shows {len(peers):,} customers who stayed and had 3 to under 5 years with us.")
    print(f"  {'Customer characteristic':<28} {'Left, 3–<5y':>12} {'Stayed, 5y+':>12} {'Stayed, 3–<5y':>15}")
    for label, field, value in (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Two-year contract", "contract", "Two_year"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("No tech support", "techSupport", "No"),
        ("Pays by electronic check", PAYMENT, "Electronic_check"),
    ):
        shares = [summarize(group, lambda row: None if row[field] is None else row[field] == value,
                            ".1%", mean) for group in groups]
        print(f"  {label:<28} {shares[0]:>12} {shares[1]:>12} {shares[2]:>15}")
    bills = ["$" + summarize(group, lambda row: row[MONTHLY], ",.2f") for group in groups]
    print(f"  {'Median monthly bill':<28} {bills[0]:>12} {bills[1]:>12} {bills[2]:>15}")
    print("Month-to-month contracts stand out among those who left, even compared with")
    print("customers who had been with us for a similar length of time.")


def billing_comparison(rows, label):
    complete = [row for row in rows if row[BILLING] in {"Yes", "No"}
                and all(row[field] is not None for field in CONTROLS)]
    paperless, paper = split(complete, BILLING, lambda value: value == "Yes")
    print(f"  {label} ({mean(map(left, complete)):.1%} overall churn)")
    for name, group in (("Paperless", paperless), ("Paper", paper)):
        count = sum(map(left, group))
        print(f"    {name}: {count / len(group):.1%} left ({count:,} of {len(group):,})")

    columns = [[1] * len(complete)]
    for field in CONTROLS:
        values = [row[field] for row in complete]
        if field[0].isupper():
            columns.append(values)
        elif field == "tenure":
            columns.append([int(value) for value in values])
        else:
            columns.extend([value == level for value in values] for level in sorted(set(values))[1:])

    controls = basis_for(columns)
    billing = [row[BILLING] == "Yes" for row in complete]
    churn = list(map(left, complete))
    weights = residual(billing, controls)
    weight_square = dot(weights, weights)
    difference = dot(weights, churn) / weight_square
    errors = residual(churn, basis_for([billing], controls))
    margin = 1.96 * sqrt(sum((weight * error) ** 2 for weight, error in zip(weights, errors))) / weight_square
    print(f"    Adjusted paperless difference: {100 * difference:+.1f} percentage points "
          f"(95% interval {100 * (difference - margin):+.1f} to {100 * (difference + margin):+.1f})")


def main():
    rows = [row for _, row in customers(DATA) if row["churn"] in {"Yes", "No"}]
    describe_long_tenure([{**row, "tenure": int(row["tenure"])}
                          for row in rows if row["tenure"] is not None])

    print("\n2. Is churn higher with paperless billing in higher-risk demographics?")
    print(f"Overall, {mean(map(left, rows)):.1%} of customers left. The two groups below can overlap.")
    print("The adjusted comparison accounts for age group, gender, household, tenure, contract,")
    print("internet service, payment method and monthly bill using complete records.")
    billing_comparison([row for row in rows if row["SeniorCitizen"] == 1], "Senior citizens")
    billing_comparison([row for row in rows if row["partner"] == row["dependents"] == "No"],
                       "Customers with neither a partner nor dependents")
    print("Paperless customers had higher observed churn in both groups, even after adjustment.")
    print("A billing change would need to be tested to find out whether it reduces churn.")


if __name__ == "__main__":
    main()
