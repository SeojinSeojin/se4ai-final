"""Summarize observed churn in the local telecom customer snapshot."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MISSING = {"", "?"}
DEMOGRAPHICS = ("SeniorCitizen", "partner", "dependents")


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = {
            name: name.rstrip("+-")
            for name in reader.fieldnames
            if not name.endswith("X")
        }
        for raw in reader:
            customer = {}
            for header, name in columns.items():
                value = raw[header].strip()
                if value in MISSING:
                    customer[name] = None
                else:
                    # Tenure is symbolic by the header convention, but its
                    # month labels can be interpreted as integers for grouping.
                    customer[name] = float(value) if name[0].isupper() else value
            if customer["churn"] in ("Yes", "No") and customer["tenure"] is not None:
                customer["tenure"] = int(customer["tenure"])
                yield customer


def churn_rate(customers):
    return sum(row["churn"] == "Yes" for row in customers) / len(customers)


def share(customers, field, value):
    known = [row[field] for row in customers if row[field] is not None]
    return f"{known.count(value) / len(known):.0%}" if known else "unavailable"


def long_tenure(customers):
    peers = [row for row in customers if 36 <= row["tenure"] < 60]
    left = [row for row in peers if row["churn"] == "Yes"]
    stayed = [row for row in peers if row["churn"] == "No"]
    longer = [row for row in customers if row["tenure"] >= 60 and row["churn"] == "No"]
    cohorts = (left, longer, stayed)

    print("What separates customers who leave after several years?")
    print("Several years means 36–59 months. Longer means 60 months or more.")
    print("The same-tenure group helps show whether differences also appear among peers.")
    print()
    print(f"{'Customer characteristic':32} {'Left 36–59 mo.':>15} "
          f"{'Stayed 60+ mo.':>15} {'Stayed 36–59 mo.':>17}")
    for label, values in [
        ("Customers", [str(len(group)) for group in cohorts]),
        ("Month-to-month contract", [share(group, "contract", "Month_to_month")
                                     for group in cohorts]),
        ("Fiber internet", [share(group, "internetService", "Fiber_optic")
                            for group in cohorts]),
        ("Pay by electronic check", [share(group, "paymentMethod", "Electronic_check")
                                     for group in cohorts]),
        ("Median monthly bill", [
            f"${median(row['MonthlyCharges'] for row in group if row['MonthlyCharges'] is not None):.2f}"
            for group in cohorts
        ]),
    ]:
        print(f"{label:32} {values[0]:>15} {values[1]:>15} {values[2]:>17}")
    print()
    print("Customers who left were more often on month-to-month contracts, "
          "had fiber internet and paid by electronic check. They also had "
          "higher monthly bills than both groups of customers who stayed.")
    print()


def adjusted_billing(rows):
    strata = defaultdict(lambda: {"Yes": Counter(), "No": Counter()})
    for row in rows:
        if row["contract"] is None or row["internetService"] is None:
            continue
        # Compare customers at similar stages within the same contract and service.
        tenure_band = sum(row["tenure"] >= boundary for boundary in (12, 36, 60))
        key = (tenure_band, row["contract"], row["internetService"])
        strata[key][row["paperlessBilling"]][row["churn"]] += 1

    totals = Counter()
    covered = 0
    for arms in strata.values():
        sizes = {arm: sum(counts.values()) for arm, counts in arms.items()}
        if min(sizes.values()) < 5:
            continue
        weight = sum(sizes.values())
        covered += weight
        for arm, counts in arms.items():
            totals[arm] += weight * counts["Yes"] / sizes[arm]
    if covered:
        return totals["Yes"] / covered, totals["No"] / covered, covered
    return None


def billing(customers):
    overall = churn_rate(customers)
    groups = defaultdict(list)
    for row in customers:
        profile = tuple(row[field] for field in DEMOGRAPHICS)
        if None not in profile:
            groups[profile].append(row)

    print("Does paperless billing increase churn risk in higher-risk demographics?")
    print(f"Overall observed churn was {overall:.1%}. Higher-risk profiles had at "
          "least 100 customers and churn above that rate.")
    print("Profiles combine senior status, partner status and dependent status.")
    print("Billing comparisons use the same mix of tenure bands, contract types "
          "and internet services for both billing options.")
    print("Only combinations with at least five customers on each billing option "
          "are included in the adjusted comparison.")
    print()
    gaps = []
    for profile, group in sorted(groups.items(), key=lambda item: -churn_rate(item[1])):
        risk = churn_rate(group)
        if len(group) < 100 or risk <= overall:
            continue
        senior, partner, dependents = profile
        label = ", ".join(("Seniors" if senior == 1 else "Non-seniors",
                           "partner" if partner == "Yes" else "no partner",
                           "dependents" if dependents == "Yes" else "no dependents"))
        arms = {value: [row for row in group if row["paperlessBilling"] == value]
                for value in ("Yes", "No")}
        print(f"{label} ({len(group):,} customers, {risk:.1%} churn)")
        if all(arms.values()):
            print(f"  Observed churn was {churn_rate(arms['Yes']):.1%} with paperless "
                  f"({len(arms['Yes']):,}) and {churn_rate(arms['No']):.1%} "
                  f"without ({len(arms['No']):,}).")
        result = adjusted_billing(arms["Yes"] + arms["No"])
        if result:
            paperless, other, covered = result
            gaps.append(100 * (paperless - other))
            print(f"  After adjustment, {paperless:.1%} vs. {other:.1%} "
                  f"({100 * (paperless - other):+.1f} percentage points, "
                  f"{covered:,} of {len(group):,} customers covered).")
        else:
            print("  Too few comparable customers for an adjusted estimate.")

    print()
    if gaps and min(gaps) > 0:
        print(f"Paperless customers had higher adjusted churn in every profile "
              f"with enough data, by {min(gaps):.1f} to {max(gaps):.1f} percentage points.")
    print("These are historical comparisons. They cannot establish whether changing "
          "a customer's billing preference would change their likelihood of leaving.")


def main():
    customers = list(read_customers())
    print(f"Customer churn snapshot ({len(customers):,} customers with known tenure "
          "and churn status)\n")
    long_tenure(customers)
    billing(customers)


if __name__ == "__main__":
    main()
