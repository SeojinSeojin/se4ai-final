"""Compare long-tenure customers and examine paperless billing by demographic."""

from math import sqrt, sumprod
from pathlib import Path
from statistics import median

import ezr
from demo_telco_01_remember import summarize
from demo_telco_03_remember import churn_stats
from demo_telco_05_blame import FIBER_TRAITS, orthonormal, residual


DEMOGRAPHICS = (
    ("SeniorCitizen", 1, "Senior citizens"),
    ("partner", "No", "Customers without a partner"),
    ("dependents", "No", "Customers without dependents"),
)
BILL = "MonthlyCharges-"
BILLING = "paperlessBilling"


def compare_tenure(rows):
    groups = [
        [row for row in rows if row["churn"] == "Yes" and 36 <= row["tenure"] < 60],
        [row for row in rows if row["churn"] == "No" and row["tenure"] >= 60],
        [row for row in rows if row["churn"] == "No" and 36 <= row["tenure"] < 60],
    ]
    print("What separates longtime customers who left from those who stayed longer?")
    for group, label in zip(groups, ("Left after 36–59 months", "Still here at 60+ months",
                                    "Still here at 36–59 months")):
        print(f"  {label} — {len(group):,} customers")
    print("  Figures below follow that order. The third group gives a same-tenure-range comparison.")
    traits = (*FIBER_TRAITS, ("internetService", "Fiber_optic", "Fiber internet"))
    for field, value, label in traits:
        counts = [summarize(row[field] for row in group if row[field] not in ("", "?"))
                  for group in groups]
        shares = [f"{count.has.get(value, 0) / count.n:.1%}" for count in counts]
        print(f"    {label} — {' / '.join(shares)}")
    bills = [median(row[BILL] for row in group if row[BILL] not in ("", "?"))
             for group in groups]
    print("    Median monthly bill — " + " / ".join(f"${bill:,.2f}" for bill in bills))


def adjusted_gap(rows, names):
    # Total charges accumulate over tenure. Customer ID is only an identifier.
    controls = [name for name in names
                if name not in ("customerID", "churn", BILLING, "TotalCharges-")
                and not name.endswith("X")]
    complete = [row for row in rows if all(row[name] not in ("", "?") for name in controls)]
    columns = [[1] * len(complete)]
    for name in controls:
        values = [row[name] for row in complete]
        if name[0].isupper() or name == "tenure":
            columns.append(values)
        else:
            for level in sorted(set(values))[1:]:
                columns.append([value == level for value in values])

    basis = orthonormal(columns)
    billing = residual([row[BILLING] == "Yes" for row in complete], basis)
    churn = residual([row["churn"] == "Yes" for row in complete], basis)
    information = sumprod(billing, billing)
    gap = sumprod(billing, churn) / information
    errors = [outcome - gap * weight for outcome, weight in zip(churn, billing)]
    margin = 1.96 * sqrt(sum((weight * error) ** 2
                             for weight, error in zip(billing, errors))) / information
    return gap, margin, len(complete)


def compare_billing(rows, names):
    overall, _, _ = churn_stats(row["churn"] for row in rows)
    print("\nDoes paperless billing increase churn risk among high-risk demographics?")
    print(f"  Overall, {overall:.1%} left. The demographic groups below each had "
          "above-average churn in this snapshot and can overlap.")
    print("  The adjusted gap compares paperless with paper billing after accounting "
          "for tenure, monthly bill, contract, payment method, services and demographics.")
    for field, value, label in DEMOGRAPHICS:
        group = [row for row in rows if row[field] == value and row[BILLING] in ("Yes", "No")]
        rate, _, _ = churn_stats(row["churn"] for row in group)
        if rate <= overall:
            continue
        print(f"  {label} ({rate:.1%} left overall)")
        for choice, method in (("Yes", "Paperless"), ("No", "Paper")):
            rate, left, total = churn_stats(row["churn"] for row in group if row[BILLING] == choice)
            print(f"    {method} — {rate:.1%} left ({left:,} of {total:,})")
        gap, margin, count = adjusted_gap(group, names)
        print(f"    Adjusted gap — {gap * 100:+.1f} percentage points "
              f"(95% confidence interval {(gap - margin) * 100:+.1f} to "
              f"{(gap + margin) * 100:+.1f}, {count:,} customers)")
    print("  These records show an association. They cannot establish whether switching "
          "customers to paper billing would reduce churn.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    rows = [dict(zip(names, row)) for row in source]
    known = [row for row in rows if row["churn"] in ("Yes", "No")]
    compare_tenure([row for row in known if row["tenure"] not in ("", "?")])
    compare_billing(known, names)


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
