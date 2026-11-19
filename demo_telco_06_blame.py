"""Compare long-tenure customers and check paperless billing within demographics."""

from collections import Counter, defaultdict
from statistics import mean, median

import ezr
from demo_telco_01_remember import MIN_GROUP_SIZE, tenure_band
from demo_telco_03_remember import DATA, churn_summary


def long_tenure(at, rows):
    churn, tenure = at["churn"], at["tenure"]
    left = [row for row in rows if row[churn] == "Yes"
            and isinstance(row[tenure], int) and row[tenure] >= 36]
    longer = [row for row in rows if row[churn] == "No"
              and isinstance(row[tenure], int) and row[tenure] >= 60]
    peers = [row for row in rows if row[churn] == "No"
             and isinstance(row[tenure], int) and 36 <= row[tenure] < 60]
    print("What separates customers who leave after several years from those who stay longer?")
    print(f"  Compared {len(left):,} customers who left after 3+ years with "
          f"{len(longer):,} still active after 5+ years.")
    print("  Share among those who left vs. those still active after 5+ years")
    for field, value, label in (
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("internetService", "Fiber_optic", "Fiber internet"),
        ("techSupport", "No", "Internet service without tech support"),
        ("paymentMethod", "Electronic_check", "Paying by electronic check"),
    ):
        index = at[field]
        a, b = (mean(row[index] == value for row in group if row[index] != "?")
                for group in (left, longer))
        print(f"    {label} — {a:.1%} vs. {b:.1%}")
    bill = at["MonthlyCharges-"]
    a, b = (median(row[bill] for row in group if row[bill] != "?")
            for group in (left, longer))
    print(f"    Median monthly bill — ${a:,.2f} vs. ${b:,.2f}")

    # Check the contract difference within the same tenure window.
    contract = at["contract"]
    a, b = (mean(row[contract] == "Month_to_month" for row in group if row[contract] != "?")
            for group in ([row for row in left if row[tenure] < 60], peers))
    print(f"  Even at 3 to under 5 years of service, {a:.1%} of those who left had "
          f"month-to-month contracts, versus {b:.1%} of those still active.")


def billing_comparison(at, rows):
    demographics = defaultdict(list)
    for row in rows:
        key = tuple(row[at[field]] for field in ("SeniorCitizen", "partner", "dependents"))
        if "?" not in key:
            demographics[key].append(row)

    churn, billing = at["churn"], at["paperlessBilling"]
    baseline = mean(row[churn] == "Yes" for row in rows)
    print("\nDoes paperless billing increase churn risk among high-risk demographics?")
    print(f"  High risk means above the overall {baseline:.1%} churn rate, among groups "
          f"of at least {MIN_GROUP_SIZE} customers defined by senior status, partner "
          "status and dependents.")

    for (senior, partner, dependents), group in sorted(demographics.items()):
        rate = mean(row[churn] == "Yes" for row in group)
        if len(group) < MIN_GROUP_SIZE or rate <= baseline:
            continue
        label = "Seniors" if senior == 1 else "Non-seniors"
        partner_label = "with a partner" if partner == "Yes" else "without a partner"
        dependents_label = "with dependents" if dependents == "Yes" else "without dependents"
        print(f"  {label} {partner_label}, {dependents_label} ({rate:.1%} overall)")
        strata = defaultdict(Counter)
        for row in group:
            key = (row[at["contract"]], row[at["internetService"]],
                   tenure_band(row[at["tenure"]]))
            if "?" not in key:
                strata[key][row[billing], row[churn]] += 1
        for status, description in (("Yes", "Paperless"), ("No", "Paper bills")):
            members = [row for row in group if row[billing] == status]
            left = sum(row[churn] == "Yes" for row in members)
            print(f"    {description} — {churn_summary(left, len(members))}")

        weighted_gap = matched = 0
        for counts in strata.values():
            paperless = counts["Yes", "Yes"] + counts["Yes", "No"]
            paper = counts["No", "Yes"] + counts["No", "No"]
            weight = min(paperless, paper)
            if weight:
                weighted_gap += weight * (counts["Yes", "Yes"] / paperless
                                          - counts["No", "Yes"] / paper)
                matched += weight
        if matched:
            print(f"    Comparable groups — {100 * weighted_gap / matched:+.1f} percentage "
                  "points for paperless.")

    print("  Comparable groups share the same contract type, internet service and tenure "
          "band (0–12, 13–24 or 25+ months). Each comparison is weighted by the size "
          "of its smaller billing group.")
    print("  These records show an association. Whether switching billing would change "
          "churn remains unknown.")


def main():
    source = ezr.csv(DATA)
    at = {name: index for index, name in enumerate(next(source))}
    rows = [row for row in source if row[at["churn"]] in ("Yes", "No")]
    long_tenure(at, rows)
    billing_comparison(at, rows)


if __name__ == "__main__":
    main()
