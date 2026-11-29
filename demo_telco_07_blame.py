"""Estimate how monthly bills and streaming subscriptions relate to churn."""

from pathlib import Path

import pandas as pd

from demo_marketing_02_guess import RESPONSE
from demo_marketing_04_flow import fit_coupon_model
from demo_telco_03_remember import CHARGES, PROFILE


STREAMING = ["streamingTV", "streamingMovies"]


def fit_model(customers, bundle, extra):
    controls = customers.drop(columns=[*PROFILE, "customerID", "churn",
                                      CHARGES, "TotalCharges-"])
    controls = controls.loc[:, ~controls.columns.str.endswith("X")]
    controls["months"] = pd.to_numeric(controls.pop("tenure"), errors="coerce")
    features = pd.get_dummies(controls.assign(contract=customers["contract"], bundle=bundle),
                              dtype=float, dummy_na=True).join(extra)
    history = features.assign(**{RESPONSE: customers["churn"].eq("Yes")})
    return fit_coupon_model(history, list(features)), features


def compare_bills(customers):
    # Group by the full service bundle, including streaming and contract.
    bundle = customers.groupby(list(PROFILE), dropna=False).ngroup()
    bills = customers[CHARGES].groupby(bundle)
    low, high = (bills.transform("quantile", q=q) for q in (0.25, 0.75))
    comparable = bills.transform("size").ge(10) & high.gt(low)
    model, features = fit_model(customers, bundle.astype(str), customers[[CHARGES]])
    rates = [
        model.predict_proba(features.loc[comparable].assign(**{CHARGES: price}))[:, 1].mean()
        for price in (low, high)
    ]
    gap = 100 * (rates[1] - rates[0])
    print("1. How much does the monthly bill matter for customers with the same services?")
    print(f"Across {comparable.sum():,} accounts in service and contract groups with at "
          "least 10 customers and a spread in bills, we compared the bill at the 25th "
          "percentile with the bill at the 75th, holding other recorded details fixed.")
    print(f"The higher bill averaged ${(high - low)[comparable].mean():.2f} more per month. "
          f"Estimated churn went from {rates[0]:.1%} to {rates[1]:.1%} "
          f"({abs(gap):.1f} percentage points {'higher' if gap >= 0 else 'lower'}).")


def compare_streaming(customers):
    eligible = customers[STREAMING].isin(["Yes", "No"]).all(axis=1)
    internet = customers.loc[eligible].copy()
    count = internet[STREAMING].eq("Yes").sum(axis=1)
    services = [field for field in PROFILE if field not in STREAMING]
    bundle = internet.groupby(services, dropna=False).ngroup()
    # Compare only bundles with customers at each streaming level.
    overlap = count.groupby(bundle).transform("nunique").eq(3)
    internet, bundle, count = internet.loc[overlap], bundle[overlap], count[overlap]
    streaming = pd.get_dummies(count, prefix="streaming", dtype=float)
    results = []
    for extra in (streaming, streaming.join(internet[CHARGES])):
        model, features = fit_model(internet, bundle.astype(str), extra)
        results.append([
            model.predict_proba(features.assign(**{
                column: float(column == f"streaming_{level}") for column in streaming
            }))[:, 1].mean()
            for level in range(3)
        ])

    typical_bills = internet[CHARGES].groupby([bundle, count]).median().unstack()
    bill_gaps = bundle.map(typical_bills[2] - typical_bills[0])
    print("\n2. Do streaming add-ons help retention once customers pay for them?")
    print(f"Among {len(internet):,} internet customers in otherwise identical service and "
          "contract groups with all three streaming options represented, the median bill "
          f"for two add-ons was ${bill_gaps.mean():.2f} higher per month on average than for none.")
    print("Estimated churn for zero, one, and two add-ons, after adjusting for other recorded details:")
    for label, rates in zip(("With the bill difference included", "Holding the monthly bill fixed"), results):
        print(f"  {label} — " + ", ".join(f"{rate:.1%}" for rate in rates))
    gap = 100 * (results[0][2] - results[0][0])
    print(f"With the bill difference included, two add-ons were associated with "
          f"{abs(gap):.1f} percentage points {'higher' if gap >= 0 else 'lower'} churn than none.")
    fixed_gap = 100 * (results[1][2] - results[1][0])
    print(f"At the same bill, the estimated churn gap was {fixed_gap:+.1f} percentage "
          "points for two add-ons compared with none.")
    print("The fixed-bill comparison is a model estimate and may compare prices rarely "
          "seen with some bundles. These records show associations and cannot tell us "
          "how much churn a discount or a streaming offer would prevent.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].dropna(subset=[CHARGES])
    compare_bills(customers)
    compare_streaming(customers)


if __name__ == "__main__":
    main()
