"""Compare long-tenure customers and examine paperless billing within risk groups."""

from math import sqrt
from statistics import mean, median

from demo_marketing_01_remember import read_moot
from demo_marketing_05_blame import describe
from demo_telco_01_remember import DATA
from demo_telco_04_remember_guess import CHARGE
from demo_telco_05_blame import PAYMENT, dot, orthonormal, residual


def compare_long_tenure(customers):
    print("What separates customers who leave after several years from longer-staying customers?")
    left = [row for row in customers
            if row["churn"] == "Yes" and row["tenure"] is not None and int(row["tenure"]) >= 36]
    stayed = [row for row in customers
              if row["churn"] == "No" and row["tenure"] is not None and int(row["tenure"]) >= 49]
    print(f"Comparing {len(left):,} customers who left after 3 or more years with "
          f"{len(stayed):,} still with us after more than 4 years.")
    print("Figures are shown in that order. Median time with us was "
          f"{median(int(row['tenure']) for row in left):g} vs "
          f"{median(int(row['tenure']) for row in stayed):g} months.")
    for label, field, value in (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Electronic check", PAYMENT, "Electronic_check"),
    ):
        rates = [mean(row[field] == value for row in group if row[field] is not None)
                 for group in (left, stayed)]
        print(f"- {label} — {rates[0]:.1%} vs {rates[1]:.1%}.")
    describe(left, stayed, (("Monthly bills in dollars", CHARGE, ".2f"),))
    print("For a limited outreach budget, start with long-tenured customers on "
          "month-to-month contracts and test whether a contract review helps retain them.")


def compare_billing(customers):
    print("\nIs paperless billing linked to higher churn in higher-risk demographic groups?")
    print(f"Overall recorded churn was {mean(row['churn'] == 'Yes' for row in customers):.1%}.")
    print("The two groups can overlap. The adjusted estimates account for tenure, "
          "contract, internet service, payment method and monthly bill.")
    fields = ("tenure", "contract", "internetService", PAYMENT, CHARGE, "paperlessBilling")
    for label, demographic in (
        ("Senior customers", lambda row: row["SeniorCitizen"] == 1),
        ("Customers with neither a partner nor dependents",
         lambda row: row["partner"] == row["dependents"] == "No"),
    ):
        rows = [row for row in customers if demographic(row)
                and row["paperlessBilling"] in ("Yes", "No")
                and all(row[field] is not None for field in fields)]
        outcome = [row["churn"] == "Yes" for row in rows]
        paperless = [row["paperlessBilling"] == "Yes" for row in rows]
        print(f"- {label} ({mean(outcome):.1%} churn overall)")
        for status, billing in ((True, "Paperless"), (False, "Paper")):
            outcomes = [left for left, enrolled in zip(outcome, paperless) if enrolled == status]
            print(f"  {billing} billing — {mean(outcomes):.1%} left "
                  f"({sum(outcomes):,} of {len(outcomes):,}).")

        controls = [[1] * len(rows), [int(row["tenure"]) for row in rows],
                    [row[CHARGE] for row in rows]]
        for field in ("contract", "internetService", PAYMENT):
            values = [row[field] for row in rows]
            for level in sorted(set(values))[1:]:
                controls.append([value == level for value in values])
        basis = orthonormal(controls)
        variation = residual(paperless, basis)
        weight = dot(variation, variation)
        difference = dot(variation, outcome) / weight
        errors = residual(outcome, orthonormal(basis + [paperless]))
        margin = 1.96 * sqrt(sum((x * error) ** 2 for x, error in zip(variation, errors))) / weight
        print(f"  After adjustment, paperless minus paper billing was {100 * difference:+.1f} "
              f"percentage points (95% confidence interval {100 * (difference - margin):+.1f} "
              f"to {100 * (difference + margin):+.1f}).")
    print("Paperless customers were more likely to leave in both groups after adjustment. "
          "These records cannot establish whether switching customers to paper bills would reduce churn.")


def main():
    customers = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    compare_long_tenure(customers)
    compare_billing(customers)


if __name__ == "__main__":
    main()
