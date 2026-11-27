"""Compare monthly bills and streaming with customer departures."""

from collections import defaultdict
from math import sqrt
from statistics import mean

from demo_telco_01_remember import DATA, SERVICES, load_customers, tenure_group
from demo_telco_05_blame import dot


BILL = "MonthlyCharges-"
STREAMING = ("streamingTV", "streamingMovies")
BASE_SERVICES = ("internetService", *(field for field in SERVICES if field not in STREAMING))


def within_groups(groups):
    """Center each column within its group and keep groups with exposure variation."""
    centered = []
    for group in groups.values():
        if len({record[0] for record in group}) < 2:
            continue
        averages = list(map(mean, zip(*group)))
        centered.extend(tuple(value - average for value, average in zip(row, averages))
                        for row in group)
    return list(zip(*centered))


def churn_gap(exposure, departures, unit):
    """Estimate a within-group slope and an approximate 95% confidence range."""
    spread = dot(exposure, exposure)
    slope = dot(exposure, departures) / spread
    margin = 1.96 * sqrt(sum(
        (x * (y - slope * x)) ** 2 for x, y in zip(exposure, departures)
    )) / spread
    return (f"{slope * unit * 100:+.1f} percentage points "
            f"(95% confidence range {(slope - margin) * unit * 100:+.1f} "
            f"to {(slope + margin) * unit * 100:+.1f})")


def main():
    price_groups = defaultdict(list)
    streaming_groups = defaultdict(list)
    similar_bills = defaultdict(list)
    for _, row in load_customers(DATA):
        services = tuple(row[field] for field in BASE_SERVICES)
        streaming = tuple(row[field] for field in STREAMING)
        tenure, contract, bill = row["tenure"], row["contract"], row[BILL]
        if row["churn"] not in ("Yes", "No") or None in (
            *services, *streaming, tenure, contract, bill
        ):
            continue
        left = row["churn"] == "Yes"
        profile = (*services, contract, tenure_group(int(tenure)))
        price_groups[(*profile, *streaming)].append((bill, left))
        if row["internetService"] in ("DSL", "Fiber_optic"):
            has_streaming = "Yes" in streaming
            streaming_groups[profile].append((has_streaming, left, bill))
            similar_bills[(*profile, int(bill // 5))].append((has_streaming, left))

    print("How much does the monthly bill matter for customers with the same services?")
    print("Comparisons account for the services on the account, contract type, and "
          "time as a customer (0–12, 13–24, or 25+ months).")
    if price := within_groups(price_groups):
        bills, departures = price
        print(f"Among {len(bills):,} customers in groups with different prices, "
              f"each extra $1 per month was associated with {churn_gap(bills, departures, 1)} "
              "in the share who left.")
    else:
        print("There was too little price variation within comparable groups.")

    print("\nDo streaming add-ons help customers stay once the higher bill is included?")
    if comparison := within_groups(streaming_groups):
        streaming, departures, bills = comparison
        premium = dot(streaming, bills) / dot(streaming, streaming)
        print(f"Among {len(streaming):,} comparable internet customers, those with "
              f"streaming TV or movies paid ${premium:.2f} more per month on average.")
        print(f"With that price difference included, the gap in the share who left "
              f"was {churn_gap(streaming, departures, 1)} for streaming versus no streaming.")
        if not within_groups(similar_bills):
            print("Within the same non-streaming services, contract and tenure group, "
                  "no $5 monthly bill band contained customers both with and without streaming. "
                  "These records give little basis for separating the effect of streaming "
                  "from the effect of its higher price.")
    else:
        print("There were too few comparable internet customers with and without streaming.")

    print("\nThese are comparisons of past customer records. They cannot show what "
          "would happen if we changed prices or offered streaming.")


if __name__ == "__main__":
    main()
