"""Compare churn by monthly bill and streaming subscription."""

from collections import defaultdict
from pathlib import Path
from statistics import mean

import ezr
from demo_telco_01_remember import FIELDS, tenure_band


STREAMING = ("streamingTV", "streamingMovies")


def matched_groups(rows, columns, compare_streaming):
    fields = FIELDS.keys() - {"paymentMethod", "paperlessBilling"}
    if compare_streaming:
        fields -= set(STREAMING)
    services = [columns[name] for name in sorted(fields)]
    tv, movies, monthly, tenure, churn = (
        columns[name] for name in (*STREAMING, "MonthlyCharges-", "tenure", "churn")
    )
    groups = defaultdict(list)
    for row in rows:
        bundle = tuple(row[i] for i in services)
        if "?" in (*bundle, row[monthly], row[tenure]) or row[churn] not in ("Yes", "No"):
            continue
        if compare_streaming and any(row[i] not in ("Yes", "No") for i in (tv, movies)):
            continue
        streaming = "Yes" in (row[tv], row[movies])
        groups[bundle, tenure_band(row[tenure])].append(
            (row[monthly], int(streaming), int(row[churn] == "Yes"))
        )
    variation = 1 if compare_streaming else 0
    return [group for group in groups.values() if len({row[variation] for row in group}) > 1]


def center(groups):
    """Remove each group's averages so estimates use within-group differences."""
    for group in groups:
        bill, streaming, churn = map(mean, zip(*group))
        for price, addon, left in group:
            yield price - bill, addon - streaming, left - churn


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(source))}
    rows = list(source)

    groups = matched_groups(rows, columns, compare_streaming=False)
    price = list(center(groups))
    slope = sum(bill * left for bill, _, left in price) / sum(bill**2 for bill, _, _ in price)
    print("How much does the monthly bill matter for customers with the same services?")
    print(f"Across {len(price):,} customers in {len(groups):,} groups with identical services "
          "(including streaming), the same contract type, and similar time as a customer, "
          f"a $10 higher monthly bill was associated with {abs(slope) * 1000:.1f} percentage "
          f"points {'higher' if slope >= 0 else 'lower'} churn.")

    groups = matched_groups(rows, columns, compare_streaming=True)
    streaming = list(center(groups))
    bill_variation = sum(bill**2 for bill, _, _ in streaming)
    addon_variation = sum(addon**2 for _, addon, _ in streaming)
    bill_addon = sum(bill * addon for bill, addon, _ in streaming)
    bill_churn = sum(bill * left for bill, _, left in streaming)
    addon_churn = sum(addon * left for _, addon, left in streaming)
    bill_gap = bill_addon / addon_variation
    churn_gap = addon_churn / addon_variation
    equal_bill_gap = (addon_churn - bill_addon * bill_churn / bill_variation) / (
        addon_variation - bill_addon**2 / bill_variation
    )
    print("\nDo streaming add-ons help keep customers?")
    print(f"Among {len(streaming):,} internet customers with comparable other services, "
          "contract type, and time as a customer, those with streaming TV or movies "
          f"paid ${abs(bill_gap):.2f} {'more' if bill_gap >= 0 else 'less'} per month on average.")
    print(f"Their churn was {abs(churn_gap) * 100:.1f} percentage points "
          f"{'higher' if churn_gap >= 0 else 'lower'}, including the difference in bills. "
          f"At the same monthly bill, the estimated gap was {abs(equal_bill_gap) * 100:.1f} "
          f"points {'higher' if equal_bill_gap >= 0 else 'lower'} for streaming customers.")
    print("The reversal suggests price may offset a retention benefit. The same-bill figure "
          "comes from a model because streaming and monthly price often move together. "
          "These records leave the effect of changing prices or adding streaming uncertain.")


if __name__ == "__main__":
    main()
