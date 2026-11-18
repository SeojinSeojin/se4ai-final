"""Compare long-tenure customers and examine paperless billing within risk groups."""

from math import sqrt

from demo_marketing_03_certify import compare
from demo_telco_01_remember import DATA, read_customers
from demo_telco_02_remember import MONTHLY
from demo_telco_05_blame import dot, orthogonal_basis, residual


def indicator(field, value, known=None):
    return lambda row: (
        None if row[field] is None or (known and row[field] not in known)
        else int(row[field] == value)
    )


def long_tenure(rows):
    print("1. What separates long-time customers who left from those who stayed longer?")
    groups = [
        [row for row in rows if row["tenure"] is not None and row["churn"] == status
         and int(row["tenure"]) >= months]
        for status, months in (("Yes", 36), ("No", 60))
    ]
    left, stayed = groups
    print(f"Comparing {len(left):,} customers who left after at least three years "
          f"with {len(stayed):,} still active after at least five years, in that order.")
    compare(
        [{**row, "left": group_index == 0}
         for group_index, group in enumerate(groups) for row in group],
        lambda row: row["left"],
        [
            ("Share on a month-to-month contract", indicator("contract", "Month_to_month"), 100),
            ("Share with fiber internet", indicator("internetService", "Fiber_optic"), 100),
            ("Share paying by electronic check", indicator("paymentMethod", "Electronic_check"), 100),
            ("Share with tech support among internet subscribers",
             indicator("techSupport", "Yes", {"Yes", "No"}), 100),
            ("Monthly bill in dollars", lambda row: row[MONTHLY], 1),
        ],
    )
    print("The groups differ in tenure by design. These comparisons describe customer "
          "profiles and cannot tell us what made someone leave.")


def billing_gap(rows):
    fields = ("contract", "internetService", "paymentMethod")
    complete = [row for row in rows if all(row[field] is not None
                for field in (*fields, "tenure", MONTHLY))]
    controls = [[1] * len(complete)]
    for field in fields:
        values = [row[field] for row in complete]
        for level in sorted(set(values))[1:]:
            controls.append([int(value == level) for value in values])
    for field in ("tenure", MONTHLY):
        values = [float(row[field]) for row in complete]
        controls.append(values)
        # Allow the association with tenure and the bill to bend at the midpoint.
        midpoint = sorted(values)[len(values) // 2]
        controls.append([max(0, value - midpoint) for value in values])

    paperless = [int(row["paperlessBilling"] == "Yes") for row in complete]
    churn = [int(row["churn"] == "Yes") for row in complete]
    basis = orthogonal_basis(controls)
    billing = residual(paperless, basis)
    outcome = residual(churn, basis)
    weight = dot(billing, billing)
    gap = dot(billing, outcome) / weight
    margin = 1.96 * sqrt(sum(
        (value * (result - value * gap)) ** 2 for value, result in zip(billing, outcome)
    )) / weight
    print(f"  Adjusted gap {100 * gap:+.1f} percentage points "
          f"(95% range {100 * (gap - margin):+.1f} to {100 * (gap + margin):+.1f}, "
          f"{len(complete):,} customers).")
    return gap - margin > 0


def paperless_billing(rows):
    print("\n2. Is paperless billing linked to higher churn in higher-risk demographics?")
    print(f"Overall, {sum(row['churn'] == 'Yes' for row in rows) / len(rows):.1%} left. "
          "The demographic groups below overlap.")
    print("Adjusted gaps account for tenure, contract, internet type, payment method and monthly bill.")
    higher = []
    for label, field, value in (
        ("Senior citizens", "SeniorCitizen", 1),
        ("Customers without a partner", "partner", "No"),
        ("Customers without dependents", "dependents", "No"),
    ):
        group = [row for row in rows if row[field] == value]
        rate = sum(row["churn"] == "Yes" for row in group) / len(group)
        print(f"{label} ({rate:.1%} left overall)")
        known = [row for row in group if row["paperlessBilling"] in {"Yes", "No"}]
        for billing, description in (("Yes", "Paperless"), ("No", "Paper bills")):
            billed = [row for row in known if row["paperlessBilling"] == billing]
            left = sum(row["churn"] == "Yes" for row in billed)
            print(f"  {description} — {left / len(billed):.1%} left ({left:,} of {len(billed):,}).")
        higher.append(billing_gap(known))
    if all(higher):
        print("Paperless customers had higher churn in all three groups even after adjustment.")
    elif any(higher):
        print("The adjusted association with higher churn was clear in some groups. "
              "A range that includes zero leaves the direction uncertain.")
    else:
        print("The adjusted comparisons give no clear evidence of higher churn with paperless billing.")
    print("These records cannot establish whether switching billing formats would change churn.")


def main():
    rows = [row for _, row in read_customers(DATA) if row["churn"] in {"Yes", "No"}]
    long_tenure(rows)
    paperless_billing(rows)


if __name__ == "__main__":
    main()
