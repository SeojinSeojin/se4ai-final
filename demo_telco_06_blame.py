"""Compare long-tenure customers and paperless billing in higher-risk groups."""

from statistics import NormalDist, median

import ezr
from demo_marketing_03_certify import compare
from demo_telco_01_remember import DATA
from demo_telco_03_remember import report


def long_tenure(customers):
    print("What separates customers who leave after several years from those who stay longer?")
    leavers = [row for row in customers if row["churn"] == "Yes"
               and row["tenure"] != "?" and 36 <= row["tenure"] < 60]
    longer = [row for row in customers if row["churn"] == "No"
              and row["tenure"] != "?" and row["tenure"] >= 60]
    print(f"  Comparing {len(leavers):,} customers who left after 3 to under 5 years "
          f"with {len(longer):,} still active after at least 5 years.")
    print("  Customer characteristics, showing those who left first")
    for field, value, label in (
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("contract", "Two_year", "Two-year contract"),
        ("internetService", "Fiber_optic", "Fiber internet"),
        ("paymentMethod", "Electronic_check", "Pays by electronic check"),
    ):
        shares = [ezr.adds(row[field] == value for row in group if row[field] not in ("?", ""))
                  for group in (leavers, longer)]
        if all(share.n for share in shares):
            print(f"    {label} — {ezr.mid(shares[0]):.1%} vs. {ezr.mid(shares[1]):.1%}")
    bills = [[row["MonthlyCharges-"] for row in group if row["MonthlyCharges-"] not in ("?", "")]
             for group in (leavers, longer)]
    if all(bills):
        print(f"    Typical monthly bill (median) — ${median(bills[0]):.2f} vs. ${median(bills[1]):.2f}")

    same_tenure = [row for row in customers if row["churn"] == "No"
                   and row["tenure"] != "?" and 36 <= row["tenure"] < 60]
    terms = [ezr.adds(row["contract"] == "Month_to_month" for row in group
                     if row["contract"] not in ("?", "")) for group in (leavers, same_tenure)]
    if all(term.n for term in terms):
        print(f"  At 3 to under 5 years, {ezr.mid(terms[0]):.1%} of leavers and "
              f"{ezr.mid(terms[1]):.1%} of active customers had month-to-month contracts.")


def billing(customers):
    print("\nDoes paperless billing increase churn risk among higher-risk demographics?")
    overall = ezr.adds(row["churn"] == "Yes" for row in customers)
    report("All customers", overall)
    print("  The two demographic groups below overlap. Each had higher overall churn.")
    critical = NormalDist().inv_cdf(0.975)
    higher = []
    for label, group in (
        ("Senior citizens", [row for row in customers if row["SeniorCitizen"] == 1]),
        ("Customers with neither a partner nor dependents",
         [row for row in customers if row["partner"] == row["dependents"] == "No"]),
    ):
        report(label, ezr.adds(row["churn"] == "Yes" for row in group))
        for subset_label, subset in (
            ("All contract types", group),
            ("Month-to-month only", [row for row in group if row["contract"] == "Month_to_month"]),
        ):
            outcomes = [[(row["churn"] == "Yes",) for row in subset
                         if row["paperlessBilling"] == setting] for setting in ("Yes", "No")]
            result = compare(outcomes, 0, critical)
            if result is None:
                print(f"    {subset_label} — too few records to compare billing options.")
                continue
            paperless, paper, low, high = result
            higher.append(low > 0)
            print(f"    {subset_label} — {paperless:.1%} paperless ({len(outcomes[0]):,} customers) "
                  f"vs. {paper:.1%} paper ({len(outcomes[1]):,} customers). "
                  f"Gap {(paperless - paper) * 100:+.1f} points "
                  f"(approx. 95% interval {low * 100:+.1f} to {high * 100:+.1f}).")
    if len(higher) == 4 and all(higher):
        print("  Paperless customers left more often in both groups, including among "
              "customers on month-to-month contracts.")
    print("  These records can show an association. Whether switching billing would "
          "change churn remains unknown.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    churn = header.index("churn")
    customers = [dict(zip(header, row)) for row in source if row[churn] in ("Yes", "No")]
    long_tenure(customers)
    billing(customers)


if __name__ == "__main__":
    main()
