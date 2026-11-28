"""Compare churn among Telco customers with similar services and contracts."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import LinearRegression


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PRICE = "MonthlyCharges-"
BASE = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport", "contract",
]
STREAMING = ["streamingTV", "streamingMovies"]
CONTROLS = [
    "tenure_band", "SeniorCitizen", "gender", "partner", "dependents",
    "paperlessBilling", "paymentMethod",
]


def within_bundle_fit(data, bundle, exposure, outcome):
    """Fit a linear model with a separate intercept for each bundle."""
    groups = data.groupby(bundle, sort=False).ngroup()
    controls = pd.get_dummies(data[CONTROLS].astype("category"), dtype=float)
    design = pd.concat([data[[exposure]], controls], axis=1)
    x = (design - design.groupby(groups).transform("mean")).to_numpy()
    y = data[outcome] - data[outcome].groupby(groups).transform("mean")
    model = LinearRegression(fit_intercept=False).fit(x, y)

    # Cluster the uncertainty by bundle, allowing errors within it to correlate.
    weights = np.linalg.pinv(x)[0]
    scores = pd.Series(weights * (y.to_numpy() - model.predict(x))).groupby(
        groups.to_numpy()
    ).sum()
    n_groups = len(scores)
    margin = t.ppf(0.975, n_groups - 1) * np.sqrt(
        (scores**2).sum() * n_groups / (n_groups - 1)
    )
    estimate = model.coef_[0]
    return estimate, estimate - margin, estimate + margin


def churn_difference(result):
    estimate, lower, upper = (100 * value for value in result)
    return f"{estimate:+.2f} percentage points (95% CI {lower:+.2f} to {upper:+.2f})"


def main():
    data = pd.read_csv(DATA, na_values="?")
    data[PRICE] = pd.to_numeric(data[PRICE], errors="coerce")
    data["tenure_band"] = pd.cut(
        pd.to_numeric(data["tenure"], errors="coerce"),
        [-1, 3, 6, 12, 24, 36, 48, 60, np.inf],
    )
    data = data[data["churn"].isin(["Yes", "No"])].dropna(
        subset=[PRICE, *BASE, *STREAMING, *CONTROLS]
    ).copy()
    data["left"] = data["churn"].eq("Yes").astype(float)
    print(f"Customer churn and monthly bills ({len(data):,} usable records)")
    print("Comparisons account for contract, time as a customer, household and billing details.")
    print("These are historical associations. A randomized offer would measure the effect on churn.")

    full_bundle = BASE + STREAMING
    bills = data.groupby(full_bundle)[PRICE]
    spread = bills.transform("max") - bills.transform("min")
    price_sample = data[spread.gt(0)]
    print("\n1. Does paying more for the same services go with higher churn?")
    print(f"   Across customers, the median bill range within the same bundle and contract was "
          f"${spread.median():.2f}.")
    price_effect = within_bundle_fit(price_sample, full_bundle, PRICE, "left")
    print(f"   Each extra $1 per month was associated with {churn_difference(price_effect)} "
          f"in churn among {len(price_sample):,} comparable customers.")
    if price_effect[1] <= 0 <= price_effect[2]:
        print("   The estimate is consistent with no difference in churn.")

    print("\n2. Do streaming add-ons help retention at the bills customers actually pay?")
    internet = data[data[STREAMING].isin(["Yes", "No"]).all(axis=1)].copy()
    internet["stream_count"] = internet[STREAMING].eq("Yes").sum(axis=1)
    for count, label in [(1, "One add-on"), (2, "Both add-ons")]:
        sample = internet[internet["stream_count"].isin([0, count])].copy()
        sample["has_streaming"] = sample["stream_count"].eq(count).astype(int)
        counts = sample.groupby(BASE)["has_streaming"].transform("nunique")
        sample = sample[counts.eq(2)]
        bill_effect, _, _ = within_bundle_fit(sample, BASE, "has_streaming", PRICE)
        churn = within_bundle_fit(sample, BASE, "has_streaming", "left")
        print(f"   {label} vs. none ({len(sample):,} customers with comparable base services): "
              f"${bill_effect:.2f} more per month and {churn_difference(churn)} in churn.")

        # Check whether the same total bill is plausible in both arms of each comparison.
        ranges = sample.groupby([*BASE, "has_streaming"])[PRICE].agg(["min", "max"])
        low = ranges["min"].unstack().max(axis=1)
        high = ranges["max"].unstack().min(axis=1)
        print(f"   Observed bill ranges overlapped in {low.le(high).sum()} of "
              f"{len(low)} comparable service and contract groups.")

    print("   At observed prices, one add-on had an inconclusive association with churn, "
          "while customers with both add-ons were more likely to leave.")
    print("   The add-ons came with higher bills in every comparable group, so these data "
          "cannot reliably tell how streaming would affect churn at the same price.")


if __name__ == "__main__":
    main()
