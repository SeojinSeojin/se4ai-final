"""Compare long-tenure customers and examine paperless billing within risk groups."""

from collections import defaultdict
from pathlib import Path
from statistics import mean

import ezr
from demo_marketing_05_blame import show_means
from demo_telco_03_remember import churn_rates


def compare_loyal_customers(columns, rows):
    tenure, churn = (columns[name] for name in ("tenure", "churn"))
    left = [row for row in rows if row[tenure] != "?"
            and 36 <= row[tenure] < 60 and row[churn] == "Yes"]
    stayed = [row for row in rows if row[tenure] != "?"
              and row[tenure] >= 60 and row[churn] == "No"]
    print("What separates customers who left after several years from those who stayed longer?")
    print(f"We compared {len(left):,} customers who left after 3 to under 5 years "
          f"with {len(stayed):,} who were still customers after 5 years or more.")
    for name, value, label in (
        ("contract", "Month_to_month", "On a month-to-month contract"),
        ("internetService", "Fiber_optic", "Had fiber internet"),
        ("techSupport", "No", "Had internet service without tech support"),
        ("onlineSecurity", "No", "Had internet service without online security"),
        ("paymentMethod", "Electronic_check", "Paid by electronic check"),
    ):
        at = columns[name]
        departed, remaining = (
            mean(row[at] == value for row in group if row[at] != "?")
            for group in (left, stayed)
        )
        print(f"- {label} — {departed:.1%} of those who left vs {remaining:.1%} of those who stayed.")
    show_means(columns, left, stayed, {"MonthlyCharges-": "Monthly bills in dollars"})

    contract = columns["contract"]
    peers = [row for row in rows if row[tenure] != "?" and 36 <= row[tenure] < 60
             and row[churn] == "No" and row[contract] != "?"]
    peer_share = mean(row[contract] == "Month_to_month" for row in peers)
    print(f"Among the {len(peers):,} customers still with us after 3 to under 5 years, "
          f"{peer_share:.1%} were on month-to-month contracts. That makes contract type "
          "a useful signal for prioritizing retention calls even within that tenure range.")


def compare_billing(columns, rows):
    billing, churn, contract, internet, tenure = (
        columns[name] for name in
        ("paperlessBilling", "churn", "contract", "internetService", "tenure")
    )
    overall = mean(row[churn] == "Yes" for row in rows)
    print("\nDoes paperless billing increase churn risk in higher-risk demographic groups?")
    print(f"Company-wide, {overall:.1%} of customers in the data had left. "
          "The demographic groups below had higher overall churn and can overlap.")
    for name, value, label in (
        ("SeniorCitizen", 1, "Senior customers"),
        ("partner", "No", "Customers without a partner"),
        ("dependents", "No", "Customers without dependents"),
    ):
        group = [row for row in rows if row[columns[name]] == value]
        print(f"\n{label} ({mean(row[churn] == 'Yes' for row in group):.1%} left overall)")
        churn_rates(group, billing, churn, {"Yes": "Paperless", "No": "Paper billing"})

        profiles = defaultdict(lambda: defaultdict(list))
        for row in group:
            if row[billing] in ("Yes", "No") and "?" not in (
                row[contract], row[internet], row[tenure]
            ):
                profile = (row[contract], row[internet], row[tenure] // 12)
                profiles[profile][row[billing]].append(row[churn] == "Yes")

        weighted_gap = weight_total = covered = 0
        for methods in profiles.values():
            paperless, paper = methods.get("Yes", []), methods.get("No", [])
            if paperless and paper:
                weight = min(len(paperless), len(paper))
                weighted_gap += weight * (mean(paperless) - mean(paper))
                weight_total += weight
                covered += len(paperless) + len(paper)
        if weight_total:
            print(f"- Within the same contract type, internet service and tenure band "
                  f"(in 12-month steps), the paperless gap averaged "
                  f"{100 * weighted_gap / weight_total:+.1f} percentage points "
                  f"across profiles covering {covered:,} customers. Each profile was "
                  "weighted by the size of its smaller billing group.")

    print("\nPaperless customers left more often in these groups. Customer records "
          "alone cannot establish whether switching someone to paper billing would "
          "make them more likely to stay.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = {name: at for at, name in enumerate(next(source))}
    rows = [row for row in source if row[columns["churn"]] in ("Yes", "No")]
    compare_loyal_customers(columns, rows)
    compare_billing(columns, rows)


if __name__ == "__main__":
    main()
