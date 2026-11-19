"""Estimate how monthly bills and streaming add-ons relate to churn."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_05_blame import churn_model

BILL = "MonthlyCharges"
STREAMING = ["streamingTV", "streamingMovies"]
SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
]


def fitted_model(features, left):
    numeric = [name for name in features if name[0].isupper() or name == "tenure"]
    return churn_model(features, numeric).fit(features, left)


def describe_gap(baseline, comparison):
    gap = 100 * (comparison - baseline)
    direction = "higher" if gap >= 0 else "lower"
    return f"{baseline:.1%} to {comparison:.1%} ({abs(gap):.1f} percentage points {direction})"


def compare_monthly_bills(features, left):
    print("How much does the monthly bill matter for customers with the same services?")
    # Measure price differences within each exact bundle, including streaming.
    bills = features.groupby(SERVICES + STREAMING)[BILL]
    centered = features.assign(MonthlyCharges=features[BILL] - bills.transform("mean"))
    profiles = centered.loc[features[BILL] + 1 <= bills.transform("max")]
    model = fitted_model(centered, left)
    baseline = model.predict_proba(profiles)[:, 1].mean()
    higher = model.predict_proba(profiles.assign(MonthlyCharges=profiles[BILL] + 1))[:, 1].mean()
    print(f"Among {len(profiles):,} customer profiles with room for a $1 increase within "
          f"their bundle's observed price range, estimated churn went from "
          f"{describe_gap(baseline, higher)} per $1 more a month.")
    print("The comparison keeps the service bundle, contract, time as a customer, "
          "and other recorded customer details fixed.")


def compare_streaming(features, left):
    print("\nAre streaming add-ons linked to better retention, and does the bill matter?")
    internet = features.loc[features["internetService"].isin(["DSL", "Fiber_optic"])].copy()
    internet["streaming"] = internet[STREAMING].eq("Yes").any(axis=1)
    # Compare only base bundles observed both with and without a streaming add-on.
    bills = internet.groupby(SERVICES + ["streaming"])[BILL]
    ranges = bills.agg(["min", "max", "mean"]).unstack().dropna()
    comparable = internet.groupby(SERVICES)["streaming"].transform("nunique").eq(2)
    profiles = internet.loc[comparable].drop(columns=[BILL, *STREAMING])
    premium = (ranges["mean"][True] - ranges["mean"][False]).mean()
    model = fitted_model(profiles, left.loc[profiles.index])
    without, with_streaming = [
        model.predict_proba(profiles.assign(streaming=enabled))[:, 1].mean()
        for enabled in (False, True)
    ]
    print(f"For {len(profiles):,} internet customers with comparable base services, "
          f"estimated churn went from {describe_gap(without, with_streaming)} with "
          "one or both streaming add-ons, allowing monthly bills to differ.")
    print(f"Across the {len(ranges)} comparable base bundles, customers with streaming "
          f"paid an average of ${premium:.2f} more per month.")
    overlaps = ranges["min"][True].le(ranges["max"][False]) & ranges["min"][False].le(
        ranges["max"][True]
    )
    print(f"Monthly price ranges overlapped in {overlaps.sum()} of those bundles. "
          "The data give us little basis to separate the appeal of streaming from "
          "the effect of the higher bill.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # Tenure is recorded in months despite its lowercase header.
    numeric = ["SeniorCitizen", "tenure", BILL]
    customers[numeric] = customers[numeric].apply(pd.to_numeric, errors="coerce")
    customers = customers.dropna(subset=[BILL, *SERVICES, *STREAMING])
    # TotalCharges is the running lifetime total, which also reflects tenure.
    features = customers.drop(columns=["customerID", "churn", "TotalCharges"])
    left = customers["churn"].eq("Yes")
    compare_monthly_bills(features, left)
    compare_streaming(features, left)
    print("\nThese comparisons describe past customers. A small trial would help "
          "measure whether a discount or streaming offer actually changes retention.")


if __name__ == "__main__":
    main()
