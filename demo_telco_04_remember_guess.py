"""Identify high-bill retention priorities and estimate churn for a sample user."""

from collections import defaultdict
from pathlib import Path

import ezr
from demo_marketing_02_guess import guess
from demo_telco_03_remember import churn_stats


BILL = "MonthlyCharges-"
PROFILE = ("Tenure", "contract", "internetService", "techSupport",
           "onlineSecurity", "paymentMethod", BILL)


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    rows = [dict(zip(names, row)) for row in source]
    known = [row for row in rows if row["churn"] in ("Yes", "No")]

    print("Which high-paying customers are most at risk of leaving?")
    bills = sorted(row[BILL] for row in rows if row[BILL] != "?")
    cutoff = bills[3 * len(bills) // 4]
    groups = defaultdict(list)
    for row in known:
        contract, internet = row["contract"], row["internetService"]
        if row[BILL] != "?" and row[BILL] >= cutoff and "?" not in (contract, internet):
            groups[contract, internet].append(row["churn"])

    print(f"Among customers billed ${cutoff:,.2f} per month or more "
          "(the top quarter, including ties), these groups had the highest recorded churn.")
    print("Groups are based on contract and internet service and have at least 50 customers.")
    ranked = [(*churn_stats(outcomes), contract, internet)
              for (contract, internet), outcomes in groups.items() if len(outcomes) >= 50]
    for rate, left, total, contract, internet in sorted(ranked, reverse=True)[:3]:
        service = "no internet service" if internet == "No" else f"{internet.replace('_', ' ')} internet"
        print(f"  {contract.replace('_', '-')} contract, {service} — "
              f"{rate:.1%} left ({left:,} of {total:,}).")

    print("\nHow likely is a new customer to leave in the next year?")
    example = rows[0]
    print(f"  Using customer {example['customerID']} as an example "
          f"({example['tenure']} month with us, "
          f"{example['contract'].replace('_', '-')} contract, ${example[BILL]:.2f}/month).")
    # Give ezr numeric tenure and a numeric 0/1 outcome so the peer mean is a rate.
    model_names = (*PROFILE, "Churn+")
    history = [[row["tenure"], *(row[name] for name in PROFILE[1:]),
                int(row["churn"] == "Yes")]
               for row in known if row["customerID"] != example["customerID"]]
    query = [example["tenure"], *(example[name] for name in PROFILE[1:])]
    prediction, count = guess(model_names, history, query, PROFILE, ("Churn+",))
    print(f"  {prediction[len(PROFILE)]:.0%} of the {count} most similar customers were recorded as leaving.")
    print("  The snapshot lacks 12 months of follow-up, so a next-year probability "
          "cannot be estimated from these data.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
