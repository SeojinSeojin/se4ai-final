"""Compare churn by monthly bill and streaming uptake in the Telco snapshot."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
STREAMING = ["streamingTV", "streamingMovies"]
OTHER_SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
]
MATCH = OTHER_SERVICES + ["contract", "tenure_band"]


def load_customers():
    columns = OTHER_SERVICES + STREAMING + ["contract", "tenure", BILL, "churn"]
    customers = pd.read_csv(DATA, usecols=columns, na_values=["?"])
    # Tenure is measured in months even though its MOOT header is lowercase.
    for column in [BILL, "tenure"]:
        customers[column] = pd.to_numeric(customers[column], errors="coerce")
    customers["left"] = customers["churn"].map({"Yes": 1, "No": 0})
    customers = customers.dropna(subset=columns + ["left"]).copy()
    customers["tenure_band"] = pd.cut(
        customers["tenure"], [-1, 3, 6, 12, 24, 36, 48, 60, np.inf]
    )
    customers["streams"] = customers[STREAMING].eq("Yes").any(axis=1)
    return customers


def within_package_price(customers):
    # Center both variables within exact packages so only within-group price
    # variation identifies the common slope of the linear probability model.
    values = [BILL, "left"]
    groups = customers.groupby(MATCH + STREAMING, observed=True)
    centered = customers[values] - groups[values].transform("mean")
    x = centered[BILL]
    y = centered["left"]
    slope = LinearRegression(fit_intercept=False).fit(x.to_frame(), y).coef_[0]

    # Cluster the uncertainty by comparison group.
    scores = (x * (y - slope * x)).groupby(groups.ngroup()).sum()
    varying = x.pow(2).groupby(groups.ngroup()).sum().gt(0)
    scores = scores[varying]
    n_groups = len(scores)
    se = np.sqrt((scores ** 2).sum() * n_groups / (n_groups - 1)) / (x ** 2).sum()
    return slope, se, n_groups


def streaming_comparison(customers):
    eligible = customers[customers["internetService"].ne("No")]
    summary = eligible.groupby(MATCH + ["streams"], observed=True).agg(
        count=("left", "size"), churn=("left", "mean"), bill=(BILL, "mean")
    )
    paired = summary.unstack("streams").dropna()
    without = paired.xs(False, level="streams", axis=1)
    with_streaming = paired.xs(True, level="streams", axis=1)
    # Give more weight to groups with more customers on both sides.
    weights = 1 / (1 / without["count"] + 1 / with_streaming["count"])
    baseline = np.average(without["churn"], weights=weights)
    streaming = np.average(with_streaming["churn"], weights=weights)
    bill_gap = np.average(with_streaming["bill"] - without["bill"], weights=weights)
    matched_count = int(without["count"].sum() + with_streaming["count"].sum())
    return baseline, streaming, bill_gap, matched_count, len(eligible)


def main():
    customers = load_customers()
    slope, se, group_count = within_package_price(customers)
    print(f"Customer churn review | {len(customers):,} usable accounts")
    print()
    print("1. How much does the monthly bill matter for the same services?")
    print(
        f"   A $5 higher monthly bill was associated with a {500 * slope:+.1f} "
        "percentage-point difference in churn."
    )
    print(
        f"   Approximate 95% interval: {500 * (slope - 1.96 * se):+.1f} to "
        f"{500 * (slope + 1.96 * se):+.1f} points, based on {group_count:,} "
        "groups with bill variation."
    )
    print("   Customers were compared within the same services, contract type and")
    print("   time-with-company band. Positive differences mean more churn.")
    print()
    print("2. Do streaming add-ons help retention once the higher bill is counted?")
    baseline, streaming, bill_gap, matched, eligible = streaming_comparison(customers)
    net = streaming - baseline
    price_part = slope * bill_gap
    price_margin = 1.96 * se * abs(bill_gap)
    direction = "higher" if net >= 0 else "lower"
    print(
        f"   Churn was {streaming:.1%} with streaming TV, movies or both and "
        f"{baseline:.1%} without either."
    )
    print(
        f"   That's {100 * abs(net):.1f} points {direction} with streaming, including "
        f"an average monthly bill of ${bill_gap:.2f} more."
    )
    print(
        f"   If the same price relationship holds across the full bill gap, the\n"
        f"   estimated bill contribution is {100 * price_part:+.1f} points. The price\n"
        f"   estimate alone puts that between {100 * (price_part - price_margin):+.1f} "
        f"and {100 * (price_part + price_margin):+.1f} points."
    )
    print(
        f"   The remaining difference is {100 * (net - price_part):+.1f} points "
        "under that pricing assumption."
    )
    print("   The data leave open whether the higher bill raises or lowers churn.")
    print(f"   The comparison covers {matched:,} of {eligible:,} internet customers")
    print("   with comparable other services, contract type and time with the company.")
    print()
    print("These are patterns in existing accounts. Discounts and streaming choices")
    print("may reflect differences between customers that the data does not capture.")


if __name__ == "__main__":
    main()
