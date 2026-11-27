"""Profile long-tenure departures and compare churn by billing preference."""

from statistics import NormalDist

from demo_marketing_03_certify import compare
from demo_marketing_05_blame import describe
from demo_telco_01_remember import DATA, SERVICES, load_customers
from demo_telco_03_remember import churn_by, print_rate
from demo_telco_05_blame import indicator


def long_tenure_profile(customers):
    print("What distinguishes customers who left after several years?")
    groups = []
    for row in customers:
        if row["tenure"] is None:
            continue
        months = int(row["tenure"])
        if row["churn"] == "Yes" and 36 <= months < 60:
            groups.append((True, row))
        elif row["churn"] == "No" and months >= 60:
            groups.append((False, row))

    left = sum(member for member, _ in groups)
    print(f"Comparing {left:,} customers who left after 36–59 months with "
          f"{len(groups) - left:,} who were still with us at 60 months or more.")
    traits = (
        ("Month-to-month contract", indicator("contract", "Month_to_month"), ".0%"),
        ("Two-year contract", indicator("contract", "Two_year"), ".0%"),
        ("Fiber internet", indicator("internetService", "Fiber_optic"), ".0%"),
        ("Monthly bill (dollars)", lambda row: row["MonthlyCharges-"], ".2f"),
        ("Electronic check", indicator("paymentMethod", "Electronic_check"), ".0%"),
        ("Paperless billing", indicator("paperlessBilling", "Yes"), ".0%"),
        ("Senior citizen", indicator("SeniorCitizen", 1), ".0%"),
        ("Has a partner", indicator("partner", "Yes"), ".0%"),
        ("Has dependents", indicator("dependents", "Yes"), ".0%"),
    ) + tuple((f"Has {label.lower()}", indicator(field, "Yes"), ".0%")
              for field, label in SERVICES.items())
    print("The clearest differences in the records were:")
    describe(groups, ("customers who left", "customers who stayed"), traits)
    print("The groups differ in tenure by design, so the traits are clues for "
          "retention outreach and may partly reflect time with the company.")


def billing_comparison(customers):
    print("\nIs paperless billing linked to higher churn in higher-risk demographics?")
    if not customers:
        print("There are no recorded churn outcomes to compare.")
        return
    overall = sum(row["churn"] == "Yes" for row in customers) / len(customers)
    demographics = (
        ("Senior citizens", "SeniorCitizen", 1),
        ("Customers without partners", "partner", "No"),
        ("Customers without dependents", "dependents", "No"),
    )
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(demographics)))
    print(f"Overall, {overall:.1%} of customers left. The groups below can overlap.")
    higher = []
    for label, field, value in demographics:
        group = [row for row in customers if row[field] == value]
        if not group:
            continue
        rate = sum(row["churn"] == "Yes" for row in group) / len(group)
        print(f"{label} ({rate:.1%} left overall)")
        if rate <= overall:
            print("  This group's churn was at or below the company-wide rate.")
            continue

        billing = "paperlessBilling"
        known = [row for row in group if row[billing] in ("Yes", "No")]
        rates = churn_by(known, billing)
        for value, method in (("Yes", "Paperless"), ("No", "Paper bills")):
            if value in rates:
                print_rate(method, rates[value])
        result = compare([(row[billing] == "Yes", row["churn"] == "Yes")
                          for row in known], critical)
        if result is None:
            print("  Too few customers in one or both billing groups to estimate a gap.")
            continue
        paperless, paper, _, _, low, high = result
        print(f"  Paperless minus paper: {(paperless - paper) * 100:+.1f} percentage points "
              f"(confidence range {low * 100:+.1f} to {high * 100:+.1f}).")
        if low > 0:
            higher.append(label.lower())

    if higher:
        print("Paperless customers left more often among " + ", ".join(higher) + ".")
    else:
        print("The comparisons did not establish higher churn with paperless billing.")
    print("The ranges allow for all three comparisons at 95% confidence overall. "
          "Differences in contracts, tenure or services could explain some of the gap. "
          "These records cannot tell us whether switching customers to paper would keep them.")


def main():
    customers = [row for _, row in load_customers(DATA) if row["churn"] in ("Yes", "No")]
    long_tenure_profile(customers)
    billing_comparison(customers)


if __name__ == "__main__":
    main()
