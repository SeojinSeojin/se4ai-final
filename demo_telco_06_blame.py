"""Describe long-tenure churn and compare billing within higher-risk groups."""

from collections import Counter
from math import sumprod
from pathlib import Path
from statistics import median

import ezr
from demo_telco_03_remember import report_rate
from demo_telco_05_blame import orthogonal_basis, residual


def tenure_profile(rows):
    print("What separates customers who leave after several years from longer-staying customers?")
    leavers = [r for r in rows if 36 <= r["tenure"] < 60 and r["churn"] == "Yes"]
    longer = [r for r in rows if r["tenure"] >= 60 and r["churn"] == "No"]
    peers = [r for r in rows if 36 <= r["tenure"] < 60 and r["churn"] == "No"]
    groups = leavers, longer, peers
    print(f"  In order below: left after 3 to under 5 years ({len(leavers):,}), "
          f"still with us at 5+ years ({len(longer):,}), and still with us at "
          f"3 to under 5 years ({len(peers):,}).")
    for field, value, label in (
        ("contract", "Month_to_month", "On month-to-month contracts"),
        ("internetService", "Fiber_optic", "Had fiber internet"),
        ("techSupport", "No", "Had internet service without tech support"),
    ):
        known = [[r[field] for r in group if r[field] not in ("?", "")] for group in groups]
        print(f"  {label} — " + " / ".join(f"{values.count(value) / len(values):.1%}"
                                             for values in known))
    print("  Median monthly bill — " + " / ".join(
        f"${median(r['MonthlyCharges-'] for r in group if r['MonthlyCharges-'] not in ('?', '')):.2f}"
        for group in groups))
    print("  Month-to-month contracts, fiber and higher bills also stood out when "
          "comparing customers in the same tenure range.")


def adjusted_gap(rows, columns):
    """Estimate the paperless rate difference after accounting for recorded controls."""
    controls = [col for col in columns
                if col.txt not in {"customerID", "churn", "paperlessBilling"}]
    complete = [r for r in rows if all(r[col.txt] not in ("?", "") for col in controls)]
    predictors = [[1.0] * len(complete)]
    for col in controls:
        values = [r[col.txt] for r in complete]
        if isinstance(col, ezr.Num) or col.txt == "tenure":
            predictors.append(values)
        else:
            predictors.extend([value == level for value in values]
                              for level in sorted(set(values))[1:])
    billing = residual([r["paperlessBilling"] == "Yes" for r in complete],
                       orthogonal_basis(predictors))
    outcome = [r["churn"] == "Yes" for r in complete]
    return 100 * sumprod(billing, outcome) / sumprod(billing, billing), len(complete)


def billing_profile(rows, columns):
    print("\nDoes paperless billing increase churn risk among high-risk demographics?")
    baseline = report_rate("All customers", Counter(r["churn"] for r in rows))
    print("  These overlapping groups each had above-average churn in this file.")
    for field, value, label in (
        ("SeniorCitizen", 1, "Senior customers"),
        ("partner", "No", "Customers without a partner"),
        ("dependents", "No", "Customers without dependents"),
    ):
        group = [r for r in rows if r[field] == value]
        if sum(r["churn"] == "Yes" for r in group) / len(group) <= baseline:
            continue
        report_rate(label, Counter(r["churn"] for r in group))
        known = [r for r in group if r["paperlessBilling"] in ("Yes", "No")]
        for value, label in (("Yes", "Paperless billing"), ("No", "Paper billing")):
            report_rate(f"  {label}", Counter(r["churn"] for r in known
                                             if r["paperlessBilling"] == value))
        gap, count = adjusted_gap(known, columns)
        print(f"    Adjusted paperless minus paper gap — {gap:+.1f} percentage points "
              f"({count:,} complete records)")
    print("  Paperless customers left more often in all three groups. The gaps "
          "shrank after accounting for recorded differences such as tenure, contracts, "
          "services, charges and payment method.")
    print("  These records cannot tell us whether switching a customer to paper bills "
          "would make them more likely to stay.")


def main():
    path = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    rows = [dict(zip(source.names, row)) for row in source.rows]
    known = [r for r in rows if r["churn"] in ("Yes", "No")]
    tenure_profile([r for r in known if r["tenure"] not in ("?", "")])
    billing_profile(known, source.cols.values())


if __name__ == "__main__":
    main()
