"""Compare long-tenure customers and assess paperless billing and churn."""

from collections import Counter
from math import erfc, sqrt
from pathlib import Path
from statistics import median

import ezr
from demo_telco_03_remember import churn_summary
from demo_telco_05_blame import feature_columns, fit_logistic, sigmoid


def tenure_report(customers):
    left = [row for row in customers
            if row["churn"] == "Yes" and 36 <= row["tenure"] < 60]
    stayed = [row for row in customers if row["churn"] == "No"]
    longer = [row for row in stayed if row["tenure"] >= 60]
    peers = [row for row in stayed if 36 <= row["tenure"] < 60]
    groups = (left, longer, peers)

    print("What separates customers who leave after several years from longer-staying customers?")
    print(f"Figures show customers who left at 36–59 months ({len(left):,}), "
          f"customers still with us at 60+ months ({len(longer):,}), and "
          f"customers still with us at 36–59 months ({len(peers):,}), in that order.")
    for field, value, label in (
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("contract", "Two_year", "Two-year contract"),
        ("internetService", "Fiber_optic", "Fiber internet"),
        ("paymentMethod", "Electronic_check", "Paid by electronic check"),
    ):
        counts = [Counter(row[field] for row in group if row[field] not in ("?", ""))
                  for group in groups]
        shares = [f"{count[value] / sum(count.values()):.1%}" for count in counts]
        print(f"  {label} — {' / '.join(shares)}")
    bills = [median(row["MonthlyCharges-"] for row in group
                    if isinstance(row["MonthlyCharges-"], (int, float))) for group in groups]
    print("  Typical monthly bill (median) — " + " / ".join(f"${bill:.2f}" for bill in bills))
    print("Month-to-month contracts are much more common among customers who left, "
          "even compared with customers still here at similar tenure. "
          "Customers who left also more often had fiber and paid by electronic check. "
          "The records describe customers at their last observation, so they cannot "
          "show what caused them to leave or how long today's customers will stay.")


def billing_report(customers, controls):
    billing = "paperlessBilling"
    print("\nIs paperless billing linked to higher churn in high-risk demographics?")
    print(f"Across the customer file, {churn_summary(Counter(row['churn'] for row in customers))}.")
    print("We examine two groups that can overlap, seniors and customers without dependents.")
    for field, value, label in (
        ("SeniorCitizen", 1, "Senior customers"),
        ("dependents", "No", "Customers without dependents"),
    ):
        group = [row for row in customers if row[field] == value]
        counts = {option: Counter(row["churn"] for row in group if row[billing] == option)
                  for option in ("Yes", "No")}
        print(f"  {label} — {churn_summary(Counter(row['churn'] for row in group))} overall")
        print(f"    Paperless — {churn_summary(counts['Yes'])}")
        print(f"    Paper bills — {churn_summary(counts['No'])}")

        rows = [row for row in group if row[billing] in counts
                and all(row[name] not in ("?", "") for name in controls)]
        outcomes = [row["churn"] == "Yes" for row in rows]
        columns = [[(i, 1) for i in range(len(rows))]]
        for name in controls:
            columns.extend(feature_columns(rows, name))
        paperless = [(i, 1) for i, row in enumerate(rows) if row[billing] == "Yes"]
        _, _, baseline_loss = fit_logistic(outcomes, columns)
        coefficients, scores, full_loss = fit_logistic(outcomes, columns + [paperless])
        offset = coefficients[-1]
        base = [score - offset * (row[billing] == "Yes") for score, row in zip(scores, rows)]
        paper, digital = [sum(sigmoid(score + shift) for score in base) / len(base)
                          for shift in (0, offset)]
        p_value = erfc(sqrt(max(0, baseline_loss - full_loss)))
        finding = ("Higher with paperless" if digital > paper else "Lower with paperless"
                   ) if p_value < 0.05 else "The adjusted comparison is inconclusive"
        print(f"    {finding}. For the same mix of {len(rows):,} customers with complete "
              f"records, estimated churn was {digital:.1%} with paperless billing and "
              f"{paper:.1%} with paper bills (p = {p_value:.2g}).")
    print("The estimates account for recorded demographics, household, tenure, "
          "contract, services, payment method and charges. The data show associations. "
          "A randomized trial would be needed to learn whether switching bills reduces churn.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    customers = [dict(zip(names, row)) for row in source]
    customers = [row for row in customers if row["churn"] in ("Yes", "No")]
    controls = [name for name in names if not name.endswith("X")
                and name not in {"customerID", "churn", "paperlessBilling"}]
    tenure_report([row for row in customers if isinstance(row["tenure"], (int, float))])
    billing_report(customers, controls)


if __name__ == "__main__":
    main()
