"""Compare long-tenure customers and examine paperless billing within risk groups."""

from collections import Counter, defaultdict
from statistics import median

from demo_telco_01_remember import DATA, load_customers
from demo_telco_02_remember import MONTHLY
from demo_telco_03_remember import churn_summary

BILLING = "paperlessBilling"
MIN_BILLING_GROUP = 30


def show_tenure(customers):
    leavers = [row for row in customers if row["churn"] == "Yes"
               and 36 <= row["tenure"] < 60]
    longer_stayers = [row for row in customers if row["churn"] == "No"
                      and row["tenure"] >= 60]
    similar_stayers = [row for row in customers if row["churn"] == "No"
                       and 36 <= row["tenure"] < 60]
    groups = (leavers, longer_stayers, similar_stayers)
    print("1. What separates customers who leave after several years from longer stayers?")
    print(f"  A: Left after 36–59 months ({len(leavers):,})")
    print(f"  B: Stayed at least 60 months ({len(longer_stayers):,})")
    print(f"  C: Recorded as staying at 36–59 months ({len(similar_stayers):,})")
    print(f"  {'Customer characteristic':29s} {'A':>8s} {'B':>8s} {'C':>8s}")
    for field, value, label in (
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("contract", "Two_year", "Two-year contract"),
        ("internetService", "Fiber_optic", "Fiber internet"),
        ("onlineSecurity", "No", "Internet, no online security"),
        ("techSupport", "No", "Internet, no tech support"),
        ("paymentMethod", "Electronic_check", "Pays by electronic check"),
    ):
        shares = []
        for group in groups:
            counts = Counter(row[field] for row in group if row[field] is not None)
            shares.append(f"{counts[value] / sum(counts.values()):.1%}")
        print(f"  {label:29s} " + " ".join(f"{share:>8s}" for share in shares))
    bills = [median(row[MONTHLY] for row in group if row[MONTHLY] is not None)
             for group in groups]
    print(f"  {'Median monthly bill':29s} " + " ".join(f"${bill:>7.2f}" for bill in bills))
    print("  Month-to-month contracts and fiber internet are more common among")
    print("  leavers in both comparisons. Those are useful signals for targeting outreach.")


def adjusted_rates(rows):
    """Weight both billing rates by the same mix of comparable accounts."""
    strata = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        key = (row["contract"], row["tenure"] // 12, row["internetService"],
               row["paymentMethod"])
        if None not in key:
            strata[key][row[BILLING]][row["churn"]] += 1

    weighted = Counter()
    covered = 0
    for groups in strata.values():
        if not (groups["Yes"] and groups["No"]):
            continue
        sizes = {billing: sum(counts.values()) for billing, counts in groups.items()}
        weight = sum(sizes.values())
        covered += weight
        for billing, counts in groups.items():
            weighted[billing] += weight * counts["Yes"] / sizes[billing]
    if covered:
        return weighted["Yes"] / covered, weighted["No"] / covered, covered
    return None


def show_billing(customers):
    demographics = defaultdict(list)
    for row in customers:
        key = (row["SeniorCitizen"], row["partner"], row["dependents"])
        if None not in key and row[BILLING] in {"Yes", "No"}:
            demographics[key].append(row)

    ranked = []
    for key, rows in demographics.items():
        counts = Counter(row[BILLING] for row in rows)
        if min(counts["Yes"], counts["No"]) >= MIN_BILLING_GROUP:
            risk = sum(row["churn"] == "Yes" for row in rows) / len(rows)
            ranked.append((risk, key, rows))

    print("\n2. Does paperless billing increase churn risk in high-risk demographics?")
    print("  The three highest-churn groups defined by senior status, partner and")
    print("  dependents, among groups with at least 30 customers per billing option.")
    print("  Adjusted rates compare customers with the same contract type, tenure")
    print("  band (12 months wide), internet service and payment method.")
    gaps = []
    for risk, (senior, partner, dependents), rows in sorted(ranked, reverse=True)[:3]:
        age = "Seniors" if senior == 1 else "Non-seniors"
        print(f"  {age}, partner {partner.lower()}, dependents {dependents.lower()} "
              f"({risk:.1%} overall churn)")
        for billing, label in (("Yes", "Paperless"), ("No", "Paper")):
            counts = Counter(row["churn"] for row in rows if row[BILLING] == billing)
            print(f"    {label:9s} {churn_summary(counts)}")
        adjusted = adjusted_rates(rows)
        if adjusted:
            paperless, paper, covered = adjusted
            gap = 100 * (paperless - paper)
            gaps.append(gap)
            print(f"    Adjusted: {paperless:.1%} paperless vs. {paper:.1%} paper "
                  f"({gap:+.1f} percentage points, {covered:,} comparable accounts)")
        else:
            print("    No comparable accounts for an adjusted estimate.")

    if gaps:
        print(f"  After adjustment, churn was higher with paperless billing in "
              f"{sum(gap > 0 for gap in gaps)} of {len(gaps)} groups.")
    print("  These records show an association. They cannot establish whether")
    print("  switching customers to paper bills would reduce churn.")


def main():
    customers = [row for row in load_customers(DATA) if row["churn"] in {"Yes", "No"}]
    for row in customers:
        if row["tenure"] is not None:
            row["tenure"] = int(row["tenure"])
    with_tenure = [row for row in customers if row["tenure"] is not None]
    show_tenure(with_tenure)
    show_billing(with_tenure)


if __name__ == "__main__":
    main()
