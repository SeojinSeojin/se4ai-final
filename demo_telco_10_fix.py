"""Estimate two retention scenarios from historical customer records."""

from pathlib import Path

import pandas as pd

from demo_marketing_02_guess import RESPONSE
from demo_marketing_04_flow import fit_coupon_model
from demo_telco_03_remember import CHARGES


def compare(customers, action, current, proposed, segments):
    """Predict both scenarios for current customers in supported segments."""
    segments = segments.reindex(customers.index)
    counts = customers.groupby([segments, action]).size().unstack(fill_value=0)
    supported = counts.index[counts[[current, proposed]].min(axis=1).ge(15)]
    target = customers[action].eq(current) & segments.isin(supported)

    controls = customers.drop(columns=[action, "customerID", "churn", "TotalCharges-"])
    controls = controls.loc[:, ~controls.columns.str.endswith("X")]
    features = pd.get_dummies(controls, dtype=float, dummy_na=True)
    segment_terms = pd.get_dummies(segments, prefix="segment", dtype=float)
    adopted = customers[action].eq(proposed).astype(float)

    def design(status):
        return features.join(segment_terms.mul(status, axis=0)).assign(adopted=status)

    history = design(adopted).assign(**{RESPONSE: customers["churn"].eq("Yes")})
    model = fit_coupon_model(history, list(history.drop(columns=RESPONSE)))
    rates = pd.DataFrame({
        "current": model.predict_proba(design(0.0).loc[target])[:, 1],
        "proposed": model.predict_proba(design(1.0).loc[target])[:, 1],
    }, index=customers.index[target])
    return rates.assign(segment=segments, drop=rates["current"] - rates["proposed"])


def describe(rates):
    averages = rates[["current", "proposed", "drop"]].mean()
    direction = "lower" if averages["drop"] >= 0 else "higher"
    return (f"{averages['current']:.1%} to {averages['proposed']:.1%} "
            f"({100 * abs(averages['drop']):.1f} percentage points {direction})")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = pd.read_csv(path, na_values="?")
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].dropna(
        subset=[CHARGES, "tenure", "internetService"]
    )
    internet = customers["internetService"].replace({
        "Fiber_optic": "Fiber optic", "No": "No internet",
    })
    first_year = customers.loc[
        customers["contract"].eq("Month_to_month") & customers["tenure"].between(0, 12)
        & customers["techSupport"].isin(["No", "Yes"])
    ]
    support = compare(first_year, "techSupport", "No", "Yes", internet)
    eligible = first_year["techSupport"].eq("No").sum()
    print("1. Free tech support in the first year")
    print(f"For {len(support):,} of {eligible:,} first-year month-to-month internet customers "
          f"without tech support, estimated churn goes from {describe(support)} if "
          "everyone adds support and their monthly bill stays the same.")

    contracts = customers.loc[customers["contract"].isin(["Month_to_month", "One_year"])]
    tenure = pd.cut(contracts["tenure"], [-1, 12, 24, 48, float("inf")],
                    labels=["first year", "13–24 months", "25–48 months", "49+ months"])
    segments = internet.loc[contracts.index] + ", " + tenure.astype("string")
    switches = compare(contracts, "contract", "Month_to_month", "One_year", segments)
    total = contracts["contract"].eq("Month_to_month").sum()
    print("\n2. Which customers to target with a one-year contract offer")
    print(f"Ranked by estimated churn reduction among customers who switch at their "
          f"current monthly bill. The ranking covers {len(switches):,} of {total:,} "
          "month-to-month customers.")
    for label, _ in switches.groupby("segment")["drop"].mean().sort_values(ascending=False).items():
        group = switches.loc[switches["segment"].eq(label)]
        print(f"  {label} ({len(group):,} customers) — {describe(group)}")

    print("\nEach reported segment had at least 15 historical customers in each "
          "comparison group. The estimates account for recorded differences such as "
          "tenure, services and monthly bills. Past records cannot establish how much "
          "either offer would reduce churn, what discount customers would accept, or "
          "how many would switch. Use the ranking to choose where to test a discount.")


if __name__ == "__main__":
    main()
