"""Describe long-tenure churn and compare billing within customer groups."""

from collections import defaultdict
from math import sqrt
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEMOGRAPHICS = ("SeniorCitizen", "partner", "dependents")
PROFILE = (
    ("contract", "Month_to_month", "Month-to-month contract"),
    ("paymentMethod", "Electronic_check", "Pays by electronic check"),
    ("paperlessBilling", "Yes", "Uses paperless billing"),
    ("internetService", "Fiber_optic", "Has fiber internet"),
    ("techSupport", "No", "Has internet but no tech support"),
    ("onlineSecurity", "No", "Has internet but no online security"),
)


def load():
    rows = ezr.csv(str(DATA))
    yield next(rows)
    for row in rows:
        yield ["?" if value == "" else value for value in row]


def long_tenure(table, at):
    leavers = [row for row in table.rows
               if row[at["churn"]] == "Yes" and isinstance(row[at["tenure"]], int)
               and row[at["tenure"]] >= 36]
    stayers = [row for row in table.rows
               if row[at["churn"]] == "No" and isinstance(row[at["tenure"]], int)
               and row[at["tenure"]] >= 60]
    print("1. What separates long-tenure leavers from customers who stay longer?")
    print(f"Compared {len(leavers):,} customers who left after at least 3 years "
          f"with {len(stayers):,} active customers who had reached at least 5 years.")
    left, stayed = (ezr.clone(table, rows) for rows in (leavers, stayers))
    differences = []
    for name, value, label in PROFILE:
        cols = [group.cols[at[name]] for group in (left, stayed)]
        a, b = (col.has.get(value, 0) / col.n for col in cols)
        differences.append((abs(a - b), label, a, b))
    for _, label, a, b in sorted(differences, reverse=True):
        print(f"  {label}: {a:.1%} of leavers vs {b:.1%} of longer-staying customers")
    charges = [ezr.mid(group.cols[at["MonthlyCharges-"]]) for group in (left, stayed)]
    print(f"  Average monthly bill: ${charges[0]:.2f} vs ${charges[1]:.2f}")
    print("These are differences between groups at different stages of tenure. "
          "They can help prioritize outreach, but the data cannot tell us "
          "whether changing a contract or service would keep someone.")


def billing_counts(rows, at):
    for billing in ("Yes", "No"):
        outcomes = ezr.adds(
            (row[at["churn"]] for row in rows if row[at["paperlessBilling"]] == billing),
            ezr.Sym(),
        )
        yield outcomes.has.get("Yes", 0), outcomes.n


def billing_risk(table, at):
    print("\n2. Does paperless billing increase churn among high-risk demographics?")
    groups = defaultdict(list)
    known = [row for row in table.rows if row[at["churn"]] in ("Yes", "No")]
    baseline = sum(row[at["churn"]] == "Yes" for row in known) / len(known)
    for row in known:
        key = tuple(row[at[name]] for name in DEMOGRAPHICS)
        if "?" not in key:
            groups[key].append(row)
    print(f"High-risk groups have at least 100 customers and churn above "
          f"the overall rate of {baseline:.1%}.")
    print("Raw rates below show churned customers over customers in each billing group.")
    strata = defaultdict(list)
    eligible = 0
    for (senior, partner, dependents), rows in sorted(groups.items()):
        churn = sum(row[at["churn"]] == "Yes" for row in rows) / len(rows)
        if len(rows) < 100 or churn <= baseline:
            continue
        (yes, ny), (no, nn) = billing_counts(rows, at)
        print(f"  {'Senior' if senior else 'Non-senior'}, partner {partner.lower()}, "
              f"dependents {dependents.lower()} ({churn:.1%} overall)")
        for label, events, total in (("Paperless", yes, ny), ("Paper", no, nn)):
            result = f"{events}/{total} ({events / total:.1%})" if total else "no customers"
            print(f"    {label}: {result}")
        for row in rows:
            tenure = row[at["tenure"]]
            contract = row[at["contract"]]
            if isinstance(tenure, int) and contract != "?" and row[at["paperlessBilling"]] in ("Yes", "No"):
                eligible += 1
                strata[senior, partner, dependents, min(tenure // 12, 5), contract].append(row)

    weight_total = paperless = paper = variance = overlap = 0
    for rows in strata.values():
        (yes, ny), (no, nn) = billing_counts(rows, at)
        if min(ny, nn) < 5:
            continue
        # Favor groups with customers on both billing methods.
        weight = ny * nn / (ny + nn)
        a, b = yes / ny, no / nn
        weight_total += weight
        paperless += weight * a
        paper += weight * b
        variance += weight**2 * (a * (1 - a) / ny + b * (1 - b) / nn)
        overlap += ny + nn
    if not weight_total:
        print("Too few comparable customers to estimate an adjusted difference.")
        return
    a, b = paperless / weight_total, paper / weight_total
    gap = a - b
    margin = 1.96 * sqrt(variance) / weight_total
    print(f"Across {overlap:,} of {eligible:,} eligible customers, comparing within "
          "the same demographic group, contract type and tenure band "
          "(one-year bands, with 5+ years pooled):")
    print(f"  Adjusted churn was {a:.1%} with paperless billing and {b:.1%} with paper "
          f"({gap * 100:+.1f} percentage points, approximate 95% interval "
          f"{(gap - margin) * 100:+.1f} to {(gap + margin) * 100:+.1f}).")
    if gap - margin > 0:
        print("Paperless customers had higher churn even after these comparisons.")
    elif gap + margin < 0:
        print("Paperless customers had lower churn after these comparisons.")
    else:
        print("The adjusted comparison does not show a clear difference.")
    print("This comparison cannot establish that switching a customer's billing "
          "method would change their chance of leaving.")


def main():
    table = ezr.Tbl(load())
    at = {name: index for index, name in enumerate(table.names)}
    long_tenure(table, at)
    billing_risk(table, at)


if __name__ == "__main__":
    main()
