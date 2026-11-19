"""Compare churn by monthly bill and streaming subscription."""

from collections import defaultdict
from statistics import median

import ezr
from demo_telco_01_remember import DATA, SERVICES


BILL = "MonthlyCharges-"
STREAMING = ("streamingTV", "streamingMovies")


def compare(rows, fields, split, labels, same_bill=False):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in fields)
        tenure_year = max(0, row["tenure"] - 1) // 12
        bill_band = row[BILL] // 5 if same_bill else None
        groups[key, tenure_year, bill_band].append(row)

    churn = [ezr.Num(), ezr.Num()]
    bills = [ezr.Num(), ezr.Num()]
    covered = 0
    for group in groups.values():
        first_side = split(group)
        sides = [[row for row in group if first_side(row) == first]
                 for first in (True, False)]
        weight = min(map(len, sides))
        if not weight:
            continue
        covered += len(group)
        for i, side in enumerate(sides):
            ezr.add(churn[i], ezr.mid(ezr.adds(row["churn"] == "Yes" for row in side)), weight)
            ezr.add(bills[i], ezr.mid(ezr.adds(row[BILL] for row in side)), weight)

    if not covered:
        print("  No group had customers on both sides, so there is no churn estimate.")
        return
    rates = [ezr.mid(col) for col in churn]
    for label, rate, bill in zip(labels, rates, bills):
        print(f"  {label} — {rate:.1%} left, average monthly bill {ezr.mid(bill):.2f} dollars")
    gap = 100 * (rates[0] - rates[1])
    print(f"  Churn gap ({labels[0].lower()} minus {labels[1].lower()}) "
          f"{gap:+.1f} percentage points across {covered:,} comparable customers.")


def split_price(group):
    typical = median(row[BILL] for row in group)
    return lambda row: row[BILL] > typical


def has_streaming(row):
    return any(row[field] == "Yes" for field in STREAMING)


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    fields = ("internetService", *SERVICES, "contract")
    required = (*fields, "tenure", BILL)
    customers = [dict(zip(header, values)) for values in source]
    rows = [row for row in customers if row["churn"] in ("Yes", "No")
            and all(row[field] not in ("", "?") for field in required)]
    print(f"Used {len(rows):,} of {len(customers):,} customers with the required details.")
    print("Each comparison uses groups with customers on both sides. "
          "Both sides get the same weight within a group, based on the smaller side.")

    print("\n1. How much does the monthly bill matter for customers with the same services?")
    print("  Compared bills above the group median with bills at or below it, "
          "for the same services, contract length and year of tenure.")
    compare(rows, fields, split_price, ("Higher bill", "Lower bill"))

    print("\n2. Do streaming add-ons help customers stay?")
    internet = [row for row in rows if row["internetService"] != "No"
                and all(row[field] in ("Yes", "No") for field in STREAMING)]
    other_fields = tuple(field for field in fields if field not in STREAMING)
    labels = ("With streaming", "Without streaming")
    print("  Compared internet customers with streaming TV, movies or both against "
          "customers with neither, matching other services, contract length and year of tenure.")
    compare(internet, other_fields, lambda group: has_streaming, labels)

    print("  Among customers also in the same $5 monthly bill band")
    compare(internet, other_fields, lambda group: has_streaming, labels, same_bill=True)
    print("  The streaming comparison shows what happened when streaming and a higher "
          "bill came together. It cannot tell us how much of the churn gap came from "
          "the bill itself. These comparisons show associations from customer records.")


if __name__ == "__main__":
    main()
