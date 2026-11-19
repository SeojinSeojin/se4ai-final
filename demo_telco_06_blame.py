"""Describe long-tenure churn and the association with paperless billing."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MISSING = {"", "?"}
DEMOGRAPHICS = ("SeniorCitizen", "partner", "dependents")
FEATURES = (
    ("contract", "Month_to_month", "Month-to-month contract"),
    ("internetService", "Fiber_optic", "Fiber internet"),
    ("paymentMethod", "Electronic_check", "Electronic check"),
    ("paperlessBilling", "Yes", "Paperless billing"),
    ("onlineSecurity", "No", "Internet service without online security"),
    ("techSupport", "No", "Internet service without tech support"),
)


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = {
            name: name.rstrip("+-") for name in reader.fieldnames
            if not name.endswith("X")
        }
        for record in reader:
            customer = {}
            for name, key in columns.items():
                value = (record[name] or "").strip()
                if value in MISSING:
                    customer[key] = None
                elif name[0].isupper():
                    customer[key] = float(value)
                else:
                    customer[key] = value
            # This file stores tenure as a lowercase field containing month counts.
            if customer["tenure"] is not None:
                customer["tenure"] = int(customer["tenure"])
            if customer["churn"] in ("Yes", "No"):
                yield customer


def churn_rate(customers):
    return sum(row["churn"] == "Yes" for row in customers) / len(customers)


def share(customers, field, value):
    known = [row[field] for row in customers if row[field] is not None]
    return known.count(value) / len(known)


def long_tenure(customers):
    mid = [row for row in customers if row["tenure"] is not None
           and 24 <= row["tenure"] < 48]
    left = [row for row in mid if row["churn"] == "Yes"]
    stayed = [row for row in customers if row["tenure"] is not None
              and row["tenure"] >= 48 and row["churn"] == "No"]
    peers = [row for row in mid if row["churn"] == "No"]

    print("1. What separates customers who leave after several years?")
    print(f"Compared {len(left):,} customers who left at 24–47 months with "
          f"{len(stayed):,} who were still customers at 48+ months.")
    print(f"{'Customer characteristic':<43} {'Left':>8} {'48+ mo.':>8}"
          f" {'24–47 mo.':>10}")
    features = sorted(
        FEATURES,
        key=lambda item: abs(share(left, *item[:2]) - share(stayed, *item[:2])),
        reverse=True,
    )
    for field, value, label in features:
        print(f"{label:<43} {share(left, field, value):>8.1%}"
              f" {share(stayed, field, value):>8.1%}"
              f" {share(peers, field, value):>10.1%}")
    charges = [median(row["MonthlyCharges"] for row in group
                      if row["MonthlyCharges"] is not None)
               for group in (left, stayed, peers)]
    print(f"{'Typical monthly bill (median)':<43} "
          f"${charges[0]:>7.2f} ${charges[1]:>7.2f} ${charges[2]:>9.2f}")
    print(f"The last column shows {len(peers):,} customers still with us at "
          "24–47 months. The contract gap is visible even at similar tenure. "
          "For a limited-budget retention pilot, start with month-to-month "
          "customers approaching their second anniversary and test outreach "
          "before committing to discounts.")
    print()


def demographic_label(profile):
    senior, partner, dependents = profile
    return ", ".join(("Senior" if senior else "Non-senior",
                      "with partner" if partner == "Yes" else "no partner",
                      "with dependents" if dependents == "Yes" else "no dependents"))


def adjusted_gap(groups):
    cells = defaultdict(lambda: {"Yes": [], "No": []})
    for profile, paperless, paper in groups:
        for row in paperless + paper:
            if row["tenure"] is None or row["contract"] is None:
                continue
            # Compare within one-year tenure bands and the same contract type.
            key = (profile, row["tenure"] // 12, row["contract"])
            cells[key][row["paperlessBilling"]].append(row)

    weighted_gap = total_weight = 0.0
    compared = 0
    for cell in cells.values():
        yes, no = cell["Yes"], cell["No"]
        if yes and no:
            weight = len(yes) * len(no) / (len(yes) + len(no))
            weighted_gap += weight * (churn_rate(yes) - churn_rate(no))
            total_weight += weight
            compared += len(yes) + len(no)
    return (weighted_gap / total_weight if total_weight else None), compared


def billing(customers):
    baseline = churn_rate(customers)
    profiles = defaultdict(list)
    for row in customers:
        profile = tuple(row[field] for field in DEMOGRAPHICS)
        if None not in profile:
            profiles[profile].append(row)

    print("2. Is paperless billing linked to churn in high-risk demographics?")
    print(f"Overall churn was {baseline:.1%}. High-risk groups here are senior, "
          "partner and dependent combinations with churn above that average. "
          "The comparison requires at least 30 customers per billing type.")
    groups = []
    for profile, rows in sorted(profiles.items(), key=lambda pair: churn_rate(pair[1]),
                                reverse=True):
        if churn_rate(rows) <= baseline:
            continue
        yes = [row for row in rows if row["paperlessBilling"] == "Yes"]
        no = [row for row in rows if row["paperlessBilling"] == "No"]
        label = demographic_label(profile)
        if min(len(yes), len(no)) < 30:
            print(f"  {label}: too few for comparison ({len(yes)} paperless, "
                  f"{len(no)} paper bills).")
            continue
        groups.append((profile, yes, no))
        gap = 100 * (churn_rate(yes) - churn_rate(no))
        print(f"  {label}: {churn_rate(yes):.1%} paperless (n={len(yes):,}) "
              f"vs {churn_rate(no):.1%} paper (n={len(no):,}), "
              f"{gap:+.1f} percentage points.")

    if groups and all(churn_rate(yes) > churn_rate(no) for _, yes, no in groups):
        print("Paperless customers had higher observed churn in every high-risk "
              "group with enough data.")
    gap, compared = adjusted_gap(groups)
    if gap is not None:
        eligible = sum(len(yes) + len(no) for _, yes, no in groups)
        print(f"Comparing people with similar tenure, the same contract type "
              f"and the same demographic profile, the paperless-minus-paper gap "
              f"was {100 * gap:+.1f} percentage points. The average gives more "
              f"weight to comparisons with more customers on both billing types "
              f"({compared:,} of {eligible:,} customers had a comparison).")
    print("These records show an association. They cannot tell us whether "
          "switching customers to paper bills would reduce churn.")


def main():
    customers = list(read_customers())
    long_tenure(customers)
    billing(customers)


if __name__ == "__main__":
    main()
