"""Compare long-tenure customers and assess paperless billing within risk groups."""

from collections import Counter, defaultdict
from statistics import mean, median

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA


def long_tenure(customers):
    left = [row for row in customers if row["churn"] == "Yes"
            and row["tenure"] is not None and 36 <= int(row["tenure"]) < 60]
    stayed = [row for row in customers if row["churn"] == "No"
              and row["tenure"] is not None and int(row["tenure"]) >= 60]
    peers = [row for row in customers if row["churn"] == "No"
             and row["tenure"] is not None and 36 <= int(row["tenure"]) < 60]
    print("What separates customers who leave after several years from those who stay longer?")
    print(f"  Comparing {len(left):,} who left after 3 to under 5 years with "
          f"{len(stayed):,} still active after 5 or more years.")
    print(f"  The last column checks the comparison against {len(peers):,} active customers "
          "with the same 3-to-under-5-year tenure range.")
    print(f"  {'Account characteristic':<28} {'Left':>9} {'Stayed 5+':>10} {'Stayed 3–<5':>12}")
    for label, field, value in (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Two-year contract", "contract", "Two_year"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("No tech support plan", "techSupport", "No"),
        ("Electronic check", "paymentMethod", "Electronic_check"),
    ):
        shares = [mean(row[field] == value for row in group if row[field] is not None)
                  for group in (left, stayed, peers)]
        print(f"  {label:<28} {shares[0]:>9.1%} {shares[1]:>10.1%} {shares[2]:>12.1%}")
    bills = [median(row["MonthlyCharges"] for row in group if row["MonthlyCharges"] is not None)
             for group in (left, stayed, peers)]
    first, longer, similar = [f"${bill:.2f}" for bill in bills]
    print(f"  {'Median monthly bill':<28} {first:>9} {longer:>10} {similar:>12}")
    print("  Month-to-month contracts stand out even within the same tenure range.")
    print("  For a small outreach budget, start with long-standing month-to-month customers.")


def billing_comparison(customers):
    print("\nDoes paperless billing increase churn risk in higher-risk demographic groups?")
    print("  These overlapping groups each had higher overall churn than the full customer base.")
    print("  Adjusted rates compare customers with the same contract, tenure band, internet")
    print("  service and payment method, using the same mix for both billing options.")
    overall = mean(row["churn"] == "Yes" for row in customers)
    print(f"  Overall churn was {overall:.1%}. Each comparison shows paperless first, then paper bills.")
    for label, field, value in (
        ("Senior citizens", "SeniorCitizen", 1),
        ("Customers without a partner", "partner", "No"),
        ("Customers without dependents", "dependents", "No"),
    ):
        group = [row for row in customers if row[field] == value]
        counts = defaultdict(Counter)
        raw = Counter()
        for row in group:
            billing = row["paperlessBilling"]
            if billing not in ("Yes", "No"):
                continue
            left = row["churn"] == "Yes"
            raw[billing, left] += 1
            details = (row["contract"], row["tenure"], row["internetService"], row["paymentMethod"])
            if None not in details:
                contract, months, internet, payment = details
                band = max(0, int(months) - 1) // 12
                counts[contract, band, internet, payment][billing, left] += 1

        weighted = Counter()
        covered = 0
        for cell in counts.values():
            paperless = cell["Yes", True] + cell["Yes", False]
            paper = cell["No", True] + cell["No", False]
            if paperless and paper:
                size = paperless + paper
                covered += size
                weighted["Yes"] += size * cell["Yes", True] / paperless
                weighted["No"] += size * cell["No", True] / paper

        totals = [raw[billing, True] + raw[billing, False] for billing in ("Yes", "No")]
        rates = [raw[billing, True] / total for billing, total in zip(("Yes", "No"), totals)]
        adjusted_yes, adjusted_no = (weighted[billing] / covered for billing in ("Yes", "No"))
        group_rate = mean(row["churn"] == "Yes" for row in group)
        print(f"  {label} ({group_rate:.1%} overall churn)")
        print(f"    Observed: {rates[0]:.1%} vs. {rates[1]:.1%} "
              f"({totals[0]:,} vs. {totals[1]:,} customers)")
        print(f"    Adjusted: {adjusted_yes:.1%} vs. {adjusted_no:.1%} "
              f"({100 * (adjusted_yes - adjusted_no):+.1f} percentage points, "
              f"{covered:,} customers in groups with both billing options)")
    print("  Paperless customers had higher churn in all three groups after adjustment.")
    print("  The records cannot establish whether")
    print("  switching a customer's billing format would change their chance of leaving.")


def main():
    customers = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    long_tenure(customers)
    billing_comparison(customers)


if __name__ == "__main__":
    main()
