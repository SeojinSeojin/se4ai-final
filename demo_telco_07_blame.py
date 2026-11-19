"""Compare observed churn among customers with similar telecom plans."""

from collections import defaultdict
from pathlib import Path
from statistics import mean

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASE_SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")


def customers():
    rows = ezr.csv(str(DATA))
    header = next(rows)
    columns = {
        name.rstrip("+-"): index
        for index, name in enumerate(header)
        if not name.endswith("X")
    }
    required = (*BASE_SERVICES, *STREAMING, "contract", "tenure", "MonthlyCharges", "churn")
    for row in rows:
        values = {name: row[columns[name]] for name in required}
        if any(value in ("?", "") for value in values.values()):
            continue
        tenure = values["tenure"]
        tenure_band = sum(tenure > cutoff for cutoff in (6, 12, 24, 48))
        base = (*(values[name] for name in BASE_SERVICES), values["contract"], tenure_band)
        streaming = tuple(values[name] for name in STREAMING)
        yield base, streaming, values["MonthlyCharges"], int(values["churn"] == "Yes")


def charge_comparison(records):
    groups = defaultdict(list)
    for base, streaming, bill, churn in records:
        groups[base, streaming].append((bill, churn))

    cross_product = squared_deviation = 0
    count = 0
    for group in groups.values():
        bills, churns = zip(*group)
        if min(bills) == max(bills):
            continue
        average_bill, average_churn = mean(bills), mean(churns)
        cross_product += sum(
            (bill - average_bill) * (churn - average_churn) for bill, churn in group
        )
        squared_deviation += sum((bill - average_bill) ** 2 for bill in bills)
        count += len(group)
    return 1000 * cross_product / squared_deviation, count


def streaming_comparison(records, similar_bill=False):
    groups = defaultdict(lambda: ([], []))
    for base, streaming, bill, churn in records:
        if base[2] == "No":
            continue
        key = (*base, int(bill // 5)) if similar_bill else base
        groups[key]["Yes" in streaming].append((bill, churn))

    bills = [0.0, 0.0]
    rates = [0.0, 0.0]
    weight_sum = count = 0
    for without, with_streaming in groups.values():
        weight = min(len(without), len(with_streaming))
        if not weight:
            continue
        for i, group in enumerate((without, with_streaming)):
            group_bills, churns = zip(*group)
            bills[i] += weight * mean(group_bills)
            rates[i] += weight * mean(churns)
        weight_sum += weight
        count += len(without) + len(with_streaming)
    if not weight_sum:
        return None
    return [bill / weight_sum for bill in bills], [rate / weight_sum for rate in rates], count


def describe_streaming(bills, rates, count):
    print(f"  No streaming: ${bills[0]:.2f}/month, {rates[0]:.1%} churn.")
    print(f"  TV and/or movies: ${bills[1]:.2f}/month, {rates[1]:.1%} churn.")
    print(f"  Streaming difference: {100 * (rates[1] - rates[0]):+.1f} percentage points"
          f" across comparable groups with {count:,} customers.")


def main():
    records = list(customers())
    change, count = charge_comparison(records)
    print("Does the monthly price matter when the services are the same?")
    print(f"  A $10 higher monthly bill was associated with {abs(change):.1f} percentage"
          f" points {'higher' if change >= 0 else 'lower'} churn.")
    print(f"  This compares {count:,} customers within groups with the same services,"
          " including streaming, the same contract type, and similar tenure.")

    print("\nDo streaming add-ons help keep customers?")
    print("  Among internet customers with the same other services, contract type,"
          " and similar tenure:")
    describe_streaming(*streaming_comparison(records))
    similar_bill = streaming_comparison(records, similar_bill=True)
    if similar_bill:
        print("  Among customers who also fell in the same $5 monthly bill range:")
        describe_streaming(*similar_bill)
    else:
        print("  No comparable group had both streaming and non-streaming customers"
              " in the same $5 bill band (such as $70 to under $75).")
        print("  There is too little overlap at similar prices to tell how much"
              " of the streaming churn gap is related to the higher bill.")
    print("\n  These are observed patterns. They cannot establish what would happen"
          " if you changed prices or added streaming to a customer's plan.")


if __name__ == "__main__":
    main()
