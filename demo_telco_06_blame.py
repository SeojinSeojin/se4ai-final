"""Compare long-tenure customers and examine paperless billing in higher-risk groups."""

from collections import defaultdict
from itertools import chain
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROFILE = (
    ("contract", "Month_to_month", "On a month-to-month contract"),
    ("internetService", "Fiber_optic", "Have fiber internet"),
    ("paymentMethod", "Electronic_check", "Pay by electronic check"),
    ("paperlessBilling", "Yes", "Use paperless billing"),
)
DEMOGRAPHICS = {
    (0, "No"): "Non-seniors without dependents",
    (1, "No"): "Seniors without dependents",
    (0, "Yes"): "Non-seniors with dependents",
    (1, "Yes"): "Seniors with dependents",
}


def load_customers():
    source = ezr.csv(str(DATA))
    names = next(source)
    # The ID is a lookup key, and tenure is measured in months despite its header.
    names[names.index("customerID")] = "customerIDX"
    names[names.index("tenure")] = "Tenure"
    rows = ([value if value != "" else "?" for value in row] for row in source)
    table = ezr.Tbl(chain([names], rows))
    churn_at = names.index("churn")
    return [
        dict(zip(names, row))
        for row in table.rows
        if row[churn_at] in ("Yes", "No")
    ]


def share(customers, column, value):
    known = [row[column] for row in customers if row[column] != "?"]
    return sum(observed == value for observed in known) / len(known)


def show_profile(leavers, stayers):
    for column, value, label in PROFILE:
        print(f"  {label}: {share(leavers, column, value):.1%} vs "
              f"{share(stayers, column, value):.1%}")

    support = [
        [row for row in group if row["internetService"] in ("Fiber_optic", "DSL")]
        for group in (leavers, stayers)
    ]
    print(f"  Have no tech support (internet customers): "
          f"{share(support[0], 'techSupport', 'No'):.1%} vs "
          f"{share(support[1], 'techSupport', 'No'):.1%}")
    charges = [
        ezr.adds((row["MonthlyCharges-"] for row in group), ezr.Num("MonthlyCharges-"))
        for group in (leavers, stayers)
    ]
    print(f"  Average monthly bill: ${ezr.mid(charges[0]):.2f} vs "
          f"${ezr.mid(charges[1]):.2f}")


def long_tenure(customers):
    leavers = [
        row for row in customers
        if row["churn"] == "Yes" and row["Tenure"] != "?" and row["Tenure"] >= 36
    ]
    stayers = [
        row for row in customers
        if row["churn"] == "No" and row["Tenure"] != "?" and row["Tenure"] >= 60
    ]
    print("1. What separates long-time customers who leave from those who stay longer?")
    print(f"Customers who left after 3+ years ({len(leavers):,}) vs customers still "
          f"with us at 5+ years ({len(stayers):,}):")
    show_profile(leavers, stayers)
    five_year_leavers = [row for row in leavers if row["Tenure"] >= 60]
    print(f"Comparing only customers with 5+ years of tenure "
          f"({len(five_year_leavers):,} leavers vs {len(stayers):,} stayers):")
    show_profile(five_year_leavers, stayers)
    print("For a limited outreach budget, start by reviewing month-to-month accounts "
          "with high bills and fiber accounts without tech support. These are "
          "observed differences, and the data do not show why individuals left.")


def comparable_billing(customers):
    strata = defaultdict(lambda: {"Yes": [], "No": []})
    for row in customers:
        tenure, contract, internet, billing = (
            row[key] for key in ("Tenure", "contract", "internetService", "paperlessBilling")
        )
        if "?" not in (tenure, contract, internet) and billing in ("Yes", "No"):
            # Separate first-year customers, then use one-year bands.
            band = max(0, (tenure - 1) // 12)
            strata[band, contract, internet][billing].append(row)

    weight_total = 0
    weighted_rates = {"Yes": 0, "No": 0}
    for billing_groups in strata.values():
        paperless, paper = billing_groups["Yes"], billing_groups["No"]
        weight = min(len(paperless), len(paper))
        if weight:
            for billing, group in billing_groups.items():
                weighted_rates[billing] += weight * share(group, "churn", "Yes")
            weight_total += weight
    if not weight_total:
        return None
    weighted_gap = (weighted_rates["Yes"] - weighted_rates["No"]) / weight_total
    return weighted_gap, weight_total


def paperless_billing(customers):
    groups = defaultdict(list)
    for row in customers:
        demographic = row["SeniorCitizen"], row["dependents"]
        if demographic in DEMOGRAPHICS:
            groups[demographic].append(row)

    overall = share(customers, "churn", "Yes")
    print("\n2. Is paperless billing linked to churn in higher-risk demographics?")
    print(f"Overall, {overall:.1%} of customers left. We split customers by senior "
          "status and whether they had dependents, then examined the two groups "
          "with the highest observed churn.")
    ranked = sorted(groups, key=lambda key: share(groups[key], "churn", "Yes"), reverse=True)
    for key in ranked[:2]:
        group = groups[key]
        print(f"\n{DEMOGRAPHICS[key]} ({share(group, 'churn', 'Yes'):.1%} left overall)")
        paperless = [row for row in group if row["paperlessBilling"] == "Yes"]
        paper = [row for row in group if row["paperlessBilling"] == "No"]
        for label, users in (("Paperless", paperless), ("Paper bills", paper)):
            left = sum(row["churn"] == "Yes" for row in users)
            print(f"  {label}: {left / len(users):.1%} left ({left:,} of {len(users):,})")
        comparison = comparable_billing(group)
        if comparison is None:
            print("  Comparable billing groups were unavailable.")
        else:
            gap, weight = comparison
            print(f"  After comparing customers with similar tenure, contract and internet "
                  f"service: {gap * 100:+.1f} percentage points for paperless billing.")
            print(f"  This comparison gives more weight to groups with more customers "
                  f"using both billing methods ({weight:,} per billing method after weighting).")
    print("\nThese are observed churn rates. Other differences between customers "
          "could explain the remaining gaps, so the data cannot tell us whether "
          "changing how customers receive their bills would reduce churn.")


if __name__ == "__main__":
    customers = load_customers()
    long_tenure(customers)
    paperless_billing(customers)
