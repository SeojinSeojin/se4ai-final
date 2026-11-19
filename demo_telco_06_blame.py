"""Describe long-tenure churn and compare paperless billing within risk groups."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_PER_BILLING_GROUP = 10


def churn_rate(rows, columns):
    return sum(row[columns["churn"]] == "Yes" for row in rows) / len(rows)


def long_tenure(table, columns):
    tenure, churn = columns["tenure"], columns["churn"]
    leavers = [row for row in table.rows if row[churn] == "Yes"
               and row[tenure] != "?" and 36 <= row[tenure] < 60]
    peers = [row for row in table.rows if row[churn] == "No"
             and row[tenure] != "?" and 36 <= row[tenure] < 60]
    longer = [row for row in table.rows if row[churn] == "No"
              and row[tenure] != "?" and row[tenure] >= 60]
    groups = [ezr.clone(table, rows) for rows in (leavers, longer, peers)]
    print("1. What separates customers who leave after several years?")
    print(f"Compared {len(leavers):,} leavers at 36–59 months with "
          f"{len(longer):,} active customers at 60+ months and "
          f"{len(peers):,} active customers at 36–59 months.")
    print(f"{'Customer characteristic':<28} {'Left 36–59':>11} "
          f"{'Active 60+':>11} {'Active 36–59':>13}")
    traits = [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Pays by electronic check", "paymentMethod", "Electronic_check"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Internet without tech support", "techSupport", "No"),
        ("Internet without security", "onlineSecurity", "No"),
        ("Paperless billing", "paperlessBilling", "Yes"),
    ]
    gaps = []
    for label, name, value in traits:
        summaries = [group.cols[columns[name]] for group in groups]
        shares = [col.has.get(value, 0) / col.n for col in summaries]
        print(f"{label:<28} {shares[0]:>11.1%} {shares[1]:>11.1%} {shares[2]:>13.1%}")
        if shares[0] > max(shares[1:]):
            gaps.append((shares[0] - shares[2], label))
    if gaps:
        labels = [label.lower() for _, label in sorted(gaps, reverse=True)[:2]]
        print(f"The largest gaps among the traits shown, compared with active customers "
              f"at the same tenure are {labels[0]} and {labels[1]}." if len(labels) == 2
              else f"The clearest difference is {labels[0]}.")
    print("Active means still with the company at the time of the snapshot.")


def billing_comparison(rows, columns):
    """Use the same tenure and contract mix for both billing rates."""
    billing, tenure, contract = (columns[name] for name in
                                 ("paperlessBilling", "tenure", "contract"))
    strata = defaultdict(lambda: {"Yes": [], "No": []})
    for row in rows:
        if row[tenure] == "?" or row[contract] == "?":
            continue
        band = sum(row[tenure] >= boundary for boundary in (12, 36, 60))
        strata[band, row[contract]][row[billing]].append(row)

    paperless_total = paper_total = count = 0
    for groups in strata.values():
        paperless, paper = groups["Yes"], groups["No"]
        if min(len(paperless), len(paper)) < MIN_PER_BILLING_GROUP:
            continue
        weight = len(paperless) + len(paper)
        paperless_total += weight * churn_rate(paperless, columns)
        paper_total += weight * churn_rate(paper, columns)
        count += weight
    return (paperless_total / count, paper_total / count, count) if count else None


def paperless_billing(table, columns):
    print("\n2. Is churn higher with paperless billing in high-risk demographics?")
    rows = [row for row in table.rows
            if row[columns["churn"]] in ("Yes", "No")
            and row[columns["paperlessBilling"]] in ("Yes", "No")]
    print(f"Overall churn among customers with known billing and churn status "
          f"was {churn_rate(rows, columns):.1%}.")
    print("The groups below overlap. The adjusted rates compare customers with "
          "the same contract type and similar tenure, using tenure bands of "
          "0–11, 12–35, 36–59 and 60+ months.")
    profiles = [
        ("Senior citizens", {"SeniorCitizen": 1}),
        ("Customers with neither a partner nor dependents", {"partner": "No", "dependents": "No"}),
        ("Seniors with neither a partner nor dependents",
         {"SeniorCitizen": 1, "partner": "No", "dependents": "No"}),
    ]
    differences = []
    for label, profile in profiles:
        group = [row for row in rows if all(row[columns[name]] == value
                                           for name, value in profile.items())]
        paperless = [row for row in group if row[columns["paperlessBilling"]] == "Yes"]
        paper = [row for row in group if row[columns["paperlessBilling"]] == "No"]
        print(f"\n{label} ({len(group):,} customers, {churn_rate(group, columns):.1%} overall churn)")
        print(f"  Observed churn was {churn_rate(paperless, columns):.1%} with paperless "
              f"billing ({len(paperless):,}) and {churn_rate(paper, columns):.1%} "
              f"with paper billing ({len(paper):,}).")
        adjusted = billing_comparison(group, columns)
        if adjusted:
            yes, no, count = adjusted
            differences.append(yes - no)
            print(f"  Adjusted rates were {yes:.1%} and {no:.1%}, respectively "
                  f"({100 * (yes - no):+.1f} percentage points, {count:,} customers).")
        else:
            print("  Too few comparable customers for an adjusted rate.")
    if len(differences) == len(profiles) and min(differences) > 0:
        print("\nPaperless customers had higher churn in all three groups "
              "after accounting for contract type and tenure.")
    print("Adjusted rates use only contract and tenure groups with at least "
          "10 customers on each billing option. These comparisons are observational. "
          "They cannot establish whether switching billing options changes churn.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt: col.at for col in table.cols.values()}
    long_tenure(table, columns)
    paperless_billing(table, columns)


if __name__ == "__main__":
    main()
