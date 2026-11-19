"""Use historical churn comparisons to inform two retention offers."""

from collections import defaultdict

import ezr
from demo_telco_01_remember import DATA, tenure_band
from demo_telco_05_blame import matched_comparison

MONTHLY, ANNUAL = "Month_to_month", "One_year"
SERVICES = {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet"}
MIN_PER_PLAN = 30


def compare(records, baseline, alternative):
    groups = defaultdict(lambda: defaultdict(ezr.Sym))
    for profile, option, churn in records:
        if option in (baseline, alternative) and not {"?", ""}.intersection(profile):
            ezr.add(groups[profile][option], churn)
    pairs = [(group[baseline], group[alternative]) for group in groups.values()
             if baseline in group and alternative in group]
    if pairs:
        before, after, _ = matched_comparison(pairs)
        return before - after, before, after, sum(a.n for a, _ in pairs), sum(b.n for _, b in pairs)


def describe(result):
    gap, before, after, n_before, n_after = result
    direction = "lower" if gap >= 0 else "higher"
    return (f"{before:.1%} vs {after:.1%} churn, {abs(gap) * 100:.1f} percentage points "
            f"{direction} ({n_before:,} vs {n_after:,} comparable customers)")


def main():
    source = ezr.csv(str(DATA))
    column = next(source).index
    fields = ("tenure", "contract", "internetService", "techSupport",
              "onlineSecurity", "paymentMethod", "churn")
    indices = [column(name) for name in fields]
    support = []
    plans = defaultdict(list)
    for row in source:
        months, plan, internet, tech, security, payment, churn = (row[i] for i in indices)
        if not isinstance(months, int) or churn not in ("Yes", "No") or internet not in SERVICES:
            continue
        if plan == MONTHLY and 0 <= months <= 12 and internet != "No":
            support.append(((internet, months // 3, security), tech, churn))
        plans[internet, tenure_band(months)].append(((months // 6, payment, tech), plan, churn))

    print("Free tech support for first-year month-to-month customers")
    result = compare(support, "No", "Yes")
    if result:
        print(f"  Without support vs with support: {describe(result)}.")
    else:
        print("  There were too few comparable customers to estimate a historical gap.")
    print("  This covers internet customers in months 0–12 with similar time as customers")
    print("  and the same internet service and online security status.")
    print("  The churn reduction from making tech support free is unknown.")

    print("\nDiscount to move month-to-month customers to one-year contracts")
    ranked = []
    for (internet, tenure), records in plans.items():
        result = compare(records, MONTHLY, ANNUAL)
        if result and min(result[-2:]) >= MIN_PER_PLAN:
            ranked.append((result, SERVICES[internet], tenure))
    print("  Historical churn, month-to-month vs one-year, ranked by the largest gap:")
    for result, service, tenure in sorted(ranked, reverse=True):
        print(f"  {service}, {tenure}: {describe(result)}.")
    print(f"  Each segment shown has at least {MIN_PER_PLAN} comparable customers on each")
    print("  plan. We compared customers with similar time as customers and the same")
    print("  payment method and tech support status.")
    print("  Both comparisons give more weight to profiles common in both groups.")
    print("  The file shows existing contracts. The effect of offering a discount is unknown.")
    print("  A randomized pilot in the top-ranked segment can measure take-up and churn.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
