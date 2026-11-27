"""Estimate churn gaps for two proposed retention offers using historical peers."""

from collections import defaultdict
from statistics import mean

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SERVICES, tenure_band
from demo_telco_07_blame import churned, monthly_bill
from demo_telco_08_blame import INTERNET, INTERNET_LABELS


MONTHLY = "Month_to_month"
SUPPORT = "techSupport"


def matched_rates(targets, peers, key):
    peer_groups = defaultdict(list)
    for row in peers:
        peer_groups[key(row)].append(churned(row))
    peer_rates = {profile: mean(outcomes) for profile, outcomes in peer_groups.items()}
    matched = [(churned(row), peer_rates[key(row)]) for row in targets
               if key(row) in peer_rates]
    if matched:
        actual, comparable = map(mean, zip(*matched))
        return actual, comparable, len(matched)


def print_gap(label, result, size):
    actual, comparable, matched = result
    gap = (actual - comparable) * 100
    direction = "lower" if gap >= 0 else "higher"
    print(f"{label} — {comparable:.1%} vs. {actual:.1%} churn, "
          f"{abs(gap):.1f} percentage points {direction} "
          f"({matched:,} of {size:,} eligible customers matched).")


def compare_support(rows):
    first_year = [row for row in rows if row["contract"] == MONTHLY
                  and row["tenure"] <= 12 and row[SUPPORT] in ("No", "Yes")]
    targets = [row for row in first_year if row[SUPPORT] == "No"]
    peers = [row for row in first_year if row[SUPPORT] == "Yes"]

    def profile(row):
        return (max(0, row["tenure"] - 1) // 3, monthly_bill(row) // 20,
                *(row[field] for field in SERVICES if field != SUPPORT))

    print("Free tech support for first-year month-to-month customers")
    result = matched_rates(targets, peers, profile)
    if result:
        print_gap("Customers with support vs. customers without it", result, len(targets))
    else:
        print("No comparable customers had tech support.")
    print("Eligible customers had internet and no tech support. The comparison uses "
          "the same other services, three-month tenure bands and $20 monthly bill bands.")
    print("The churn gap is a starting estimate. The records do not measure the "
          "effect of giving support away or how many customers would use it.")


def compare_contracts(rows):
    def segment(row):
        return tenure_band(row["tenure"]), INTERNET_LABELS[row[INTERNET]]

    def profile(row):
        return (max(0, row["tenure"] - 1) // 6, *(row[field] for field in SERVICES))

    targets, peers = defaultdict(list), defaultdict(list)
    for row in rows:
        if row[INTERNET] in INTERNET_LABELS:
            if row["contract"] == MONTHLY:
                targets[segment(row)].append(row)
            elif row["contract"] == "One_year":
                peers[segment(row)].append(row)

    print("\nDiscount to switch from month-to-month to a one-year contract")
    print("Segments are ranked by how much lower churn was on one-year contracts. "
          "The comparison uses customers with the same services and similar tenure.")
    ranked = []
    for group, customers in targets.items():
        result = matched_rates(customers, peers[group], profile)
        if result and result[2] >= 20:
            actual, comparable, _ = result
            ranked.append((actual - comparable, group, result, len(customers)))

    for _, (tenure, internet), result, size in sorted(ranked, reverse=True):
        print_gap(f"- {internet}, {tenure}", result, size)
    if not ranked:
        print("Too few comparable customers to rank segments.")
    print("The ranking includes segments with at least 20 matched month-to-month customers. "
          "It compares existing contract choices. The effect of the discount offer "
          "depends on who switches and how switching changes their churn, which these "
          "records cannot establish.")


def main():
    fields = (*SERVICES, "contract", "tenure")
    rows = [dict(row, tenure=int(row["tenure"])) for row in read_moot(DATA)
            if row["churn"] in ("Yes", "No")
            and all(row[field] not in (None, "") for field in fields)]
    compare_support([row for row in rows if monthly_bill(row) is not None])
    compare_contracts(rows)


if __name__ == "__main__":
    main()
