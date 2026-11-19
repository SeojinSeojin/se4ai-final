"""Compare historical churn for two proposed retention offers."""

from collections import defaultdict
from pathlib import Path

import ezr
from demo_telco_07_blame import BILL, SERVICES, STREAMING, compare, grouped

MONTHLY, YEARLY = "Month_to_month", "One_year"
INTERNET_LABELS = {"No": "No internet", "Fiber_optic": "Fiber", "DSL": "DSL"}
DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def matched_rates(groups, field, before, after, minimum=1):
    pairs = [
        ([row for row in group if row[field] == before],
         [row for row in group if row[field] == after])
        for group in groups
    ]
    pairs = [(left, right) for left, right in pairs if left and right]
    counts = [sum(len(pair[side]) for pair in pairs) for side in (0, 1)]
    if min(counts) >= minimum:
        _, (baseline, alternative, _, _) = compare(pairs, lambda pair: pair)
        return baseline, alternative, counts


def describe(result):
    baseline, alternative, (before, after) = result
    gap = 100 * (baseline - alternative)
    direction = "lower" if gap >= 0 else "higher"
    return (f"{baseline:.1%} vs {alternative:.1%} churn, "
            f"{abs(gap):.1f} percentage points {direction} "
            f"({before:,} vs {after:,} comparable customers)")


def support_report(rows):
    print("Free tech support for month-to-month customers in their first year")
    eligible = [row for row in rows if row["contract"] == MONTHLY
                and 1 <= row["tenure"] <= 12 and row["internetService"] != "No"
                and row["techSupport"] in ("No", "Yes")]
    controls = tuple(field for field in SERVICES + STREAMING if field != "techSupport")
    result = matched_rates(grouped(eligible, controls), "techSupport", "No", "Yes")
    if result:
        print(f"  Without vs with support: {describe(result)}.")
        print("  The comparison uses internet customers with similar tenure and the same other services.")
    else:
        print("  Too few comparable customers had both support options.")
    print("  The churn drop from a free offer is unknown. The records show who had support.")


def contract_report(rows):
    print("\nWhich customers should get a discount to switch to a one-year contract?")
    segments = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["contract"] not in (MONTHLY, YEARLY):
            continue
        months = row["tenure"]
        tenure = ("0–12 months" if months <= 12 else
                  "13–24 months" if months <= 24 else
                  "25–48 months" if months <= 48 else "49+ months")
        segment = INTERNET_LABELS.get(row["internetService"], row["internetService"]), tenure
        # Compare contracts among customers with similar tenure and service options.
        key = (months // 6, row["phoneService"], row["techSupport"], row["onlineSecurity"])
        segments[segment][key].append(row)

    ranked, sparse = [], []
    for (internet, tenure), peers in segments.items():
        result = matched_rates(peers.values(), "contract", MONTHLY, YEARLY, minimum=30)
        if result:
            ranked.append((result[0] - result[1], internet, tenure, result))
        else:
            sparse.append(f"{internet} ({tenure})")
    if ranked and max(ranked)[0] > 0:
        print("  Start a pilot with the segment at the top of this list.")
    elif not ranked:
        print("  Too few comparable customers to rank segments.")
    for _, internet, tenure, result in sorted(ranked, reverse=True):
        print(f"  {internet}, {tenure}: {describe(result)}.")
    print("  Rates are shown for month-to-month vs one-year customers. Each segment "
          "has at least 30 comparable customers on each contract. The comparison "
          "accounts for time with the company, phone service, tech support and online security.")
    if sparse:
        print(f"  Too few comparable customers to rank {', '.join(sorted(sparse))}.")
    print("  The records do not show who would accept a discount or how much the offer "
          "would change churn. A pilot can measure both before a wider rollout.")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    fields = (*SERVICES, *STREAMING, "contract", "tenure", BILL)
    rows = [dict(zip(names, values)) for values in source]
    rows = [row for row in rows if row["churn"] in ("Yes", "No")
            and all(row[field] not in ("?", "") for field in fields)]
    support_report(rows)
    contract_report(rows)


if __name__ == "__main__":
    main()
