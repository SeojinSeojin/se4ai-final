"""Use historical churn comparisons to prioritize two retention offers."""

from collections import defaultdict

import ezr
from demo_telco_01_remember import DATA, MIN_GROUP
from demo_telco_03_remember import describe
from demo_telco_05_blame import matched_gap


MONTHLY = "Month_to_month"
ANNUAL = "One_year"
INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
CONTROL_FIELDS = ("onlineSecurity", "onlineBackup", "paymentMethod")


def matched_counts(groups, first, second):
    comparable = [group for group in groups.values()
                  if group.get(first) and group.get(second)]
    return tuple(sum(len(group[option]) for group in comparable)
                 for option in (first, second))


def support_offer(customers):
    print("Free tech support for first-year month-to-month customers")
    print("  This comparison covers customers with internet service.")
    groups = defaultdict(lambda: defaultdict(list))
    outcomes = defaultdict(list)
    for row in customers:
        months, support = row["tenure"], row["techSupport"]
        if (row["contract"] == MONTHLY and 0 <= months <= 12
                and row["internetService"] in ("DSL", "Fiber_optic")
                and support in ("Yes", "No")):
            left = row["churn"] == "Yes"
            outcomes[support].append(left)
            controls = (row["internetService"], (max(1, months) - 1) // 3,
                        *(row[field] for field in CONTROL_FIELDS))
            if "?" not in controls:
                groups[controls][support].append(left)

    for option, label in (("No", "Without tech support"), ("Yes", "With tech support")):
        if outcomes[option]:
            describe(label, outcomes[option])
    result = matched_gap(groups, "No", "Yes")
    if result:
        gap, _, _ = result
        eligible, comparison = matched_counts(groups, "No", "Yes")
        print(f"  Historical churn was {abs(gap) * 100:.1f} percentage points "
              f"{'lower' if gap >= 0 else 'higher'} with support after matching.")
        print(f"  The comparison covers {eligible:,} of {len(outcomes['No']):,} eligible "
              f"customers without support and {comparison:,} with support.")
    else:
        print("  There were too few comparable customers to estimate a gap.")
    print("  This gives a starting point for a pilot. The drop from offering free support is unknown.")


def contract_offer(customers):
    print("\nDiscount to switch from month-to-month to a one-year contract")
    segments = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in customers:
        contract, internet, months = row["contract"], row["internetService"], row["tenure"]
        if contract in (MONTHLY, ANNUAL) and internet in INTERNET:
            year = (max(1, months) - 1) // 12
            controls = ((max(1, months) - 1) // 3, row["techSupport"],
                        *(row[field] for field in CONTROL_FIELDS))
            if "?" not in controls:
                segments[internet, min(year, 2)][controls][contract].append(row["churn"] == "Yes")

    ranked = []
    excluded = []
    for (internet, tenure_band), groups in segments.items():
        monthly, annual = matched_counts(groups, MONTHLY, ANNUAL)
        if monthly + annual >= MIN_GROUP and min(monthly, annual) >= 30:
            gap, _, _ = matched_gap(groups, MONTHLY, ANNUAL)
            ranked.append((gap, INTERNET[internet], tenure_band, monthly, annual))
        else:
            excluded.append((INTERNET[internet], tenure_band))

    print("  Segments by internet service and time as a customer, ranked by historical churn gap.")
    print("  Each segment has at least 100 comparable customers, including at least 30 on each contract.")
    if not ranked:
        print("  No segment met those sample sizes.")
    bands = ("first year", "second year", "third year or later")
    for gap, internet, band, monthly, annual in sorted(ranked, reverse=True):
        print(f"  {internet}, {bands[band]} — {abs(gap) * 100:.1f} percentage points "
              f"{'lower' if gap >= 0 else 'higher'} on a one-year contract "
              f"({monthly:,} monthly and {annual:,} one-year customers).")
    if excluded:
        labels = ", ".join(f"{internet} ({bands[band]})" for internet, band in sorted(excluded))
        print(f"  Too few comparable customers to rank {labels}.")
    if ranked and max(ranked)[0] > 0:
        _, internet, band, _, _ = max(ranked)
        print(f"  First candidate for a limited pilot — {internet}, {bands[band]}.")
    print("  The records show past contract choices. A randomized discount pilot can measure")
    print("  how many customers switch and how much the offer changes churn.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    churn, tenure = (header.index(field) for field in ("churn", "tenure"))
    customers = [dict(zip(header, row)) for row in source
                 if row[churn] in ("Yes", "No") and isinstance(row[tenure], (int, float))]
    print("I compared customers in the same three-month tenure band with the same")
    print("online security, online backup and payment method. Comparisons also use")
    print("the same internet service and, for the contract offer, the same tech support status.\n")
    support_offer(customers)
    contract_offer(customers)


if __name__ == "__main__":
    main()
