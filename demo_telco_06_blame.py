"""Profile long-tenure departures and compare churn by billing preference."""

from collections import Counter, defaultdict
from pathlib import Path

import ezr
from demo_telco_03_remember import print_rates


def tenure_profile(rows, columns):
    tenure, churn = (columns[name] for name in ("tenure", "churn"))
    groups = (
        [row for row in rows if row[tenure] != "?" and
         36 <= row[tenure] < 60 and row[churn] == "Yes"],
        [row for row in rows if row[tenure] != "?" and
         row[tenure] >= 60 and row[churn] == "No"],
        [row for row in rows if row[tenure] != "?" and
         36 <= row[tenure] < 60 and row[churn] == "No"],
    )
    left, longer, peers = map(len, groups)
    print("What sets customers who leave after several years apart?")
    print(f"Compared {left:,} customers who left after 3 to under 5 years with "
          f"{longer:,} who stayed 5 years or more.")
    print(f"The last column shows {peers:,} customers who stayed and had the "
          "same 3-to-under-5-year tenure as those who left.")
    print(f"{'Customer characteristic':26} {'Left 3–<5 yr':>12} "
          f"{'Stayed 5+ yr':>12} {'Stayed 3–<5 yr':>14}")
    for field, value, label in (
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("internetService", "Fiber_optic", "Fiber internet"),
        ("techSupport", "No", "Internet without tech help"),
        ("onlineSecurity", "No", "Internet without security"),
        ("paymentMethod", "Electronic_check", "Pays by electronic check"),
    ):
        index = columns[field]
        known = [[row[index] for row in group if row[index] != "?"] for group in groups]
        rates = [f"{values.count(value) / len(values):.1%}" if values else "n/a"
                 for values in known]
        print(f"{label:26} {rates[0]:>12} {rates[1]:>12} {rates[2]:>14}")
    print("Month-to-month contracts show the largest gap versus customers who stayed "
          "5 years or more. Within the same tenure range, fiber service and "
          "month-to-month contracts show the largest gaps. Start retention outreach "
          "with long-tenure customers on month-to-month contracts.")


def billing_comparison(rows, columns):
    senior, partner, dependents, billing, contract, churn = (
        columns[name] for name in
        ("SeniorCitizen", "partner", "dependents", "paperlessBilling", "contract", "churn")
    )
    print("\nDoes paperless billing increase churn risk in higher-risk demographics?")
    print_rates([("All customers", Counter(row[churn] for row in rows))])
    for label, group in (
        ("Senior citizens", [row for row in rows if row[senior] == 1]),
        ("Customers without a partner or dependents",
         [row for row in rows if row[partner] == row[dependents] == "No"]),
    ):
        print_rates([(label, Counter(row[churn] for row in group))])
        observed = defaultdict(Counter)
        by_contract = defaultdict(lambda: defaultdict(Counter))
        for row in group:
            method = row[billing]
            if method in ("Yes", "No"):
                observed[method][row[churn]] += 1
                if row[contract] != "?":
                    by_contract[row[contract]][method][row[churn]] += 1
        print_rates((f"  {title}", observed[method]) for method, title in
                    (("Yes", "Paperless bills"), ("No", "Paper bills")))

        # Give both billing groups the same contract distribution.
        adjusted = Counter()
        total = 0
        for methods in by_contract.values():
            if methods["Yes"] and methods["No"]:
                weight = sum(sum(counts.values()) for counts in methods.values())
                total += weight
                for method, counts in methods.items():
                    adjusted[method] += weight * counts["Yes"] / sum(counts.values())
        if total:
            paperless, paper = (adjusted[method] / total for method in ("Yes", "No"))
            print(f"  With the same contract mix, {paperless:.1%} vs. {paper:.1%} "
                  f"({100 * (paperless - paper):+.1f} percentage points for paperless).")
        else:
            print("  A contract-adjusted comparison requires both billing methods "
                  "within a contract type.")
    print("The groups overlap. Paperless customers left more often in both groups, "
          "even after accounting for contract type. These records show an association. "
          "Whether switching customers to paper bills would reduce churn remains unknown.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(source))}
    rows = [row for row in source if row[columns["churn"]] in ("Yes", "No")]
    tenure_profile(rows, columns)
    billing_comparison(rows, columns)


if __name__ == "__main__":
    main()
