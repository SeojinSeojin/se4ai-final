"""Estimate churn under free tech support and a switch to a one-year contract."""

import pandas as pd
from threadpoolctl import threadpool_limits

from demo_marketing_01_remember import load_customers
from demo_telco_05_blame import fit_churn
from demo_telco_07_blame import BILL, CONTROLS, SERVICES, average_churn

MONTHLY = "Month_to_month"
ANNUAL = "One_year"


def report_support(features, churn):
    peers = features.loc[
        features.contract.eq(MONTHLY) & features.Tenure.between(0, 12)
        & features.techSupport.isin(["Yes", "No"])
    ].drop(columns="contract")
    model = fit_churn(peers, churn.loc[peers.index])
    eligible = peers.loc[peers.techSupport.eq("No")]
    before = average_churn(model, eligible)
    after = average_churn(model, eligible.assign(techSupport="Yes"))
    print("What if we give first-year monthly customers free tech support?")
    print(f"  For {len(eligible):,} internet customers who lack tech support, estimated "
          f"churn goes from {before:.1%} to {after:.1%} "
          f"({100 * (before - after):+.1f} percentage points of churn avoided).")
    first_year = features.contract.eq(MONTHLY) & features.Tenure.between(0, 12)
    overall_drop = (before - after) * len(eligible) / first_year.sum()
    print(f"  Across all {first_year.sum():,} first-year monthly customers, that is "
          f"{100 * overall_drop:+.1f} percentage points of churn avoided if every eligible "
          "customer takes the add-on and everyone else's churn stays the same.")


def report_contract(features, churn):
    peers = features.loc[features.contract.isin([MONTHLY, ANNUAL])]
    model = fit_churn(peers, churn.loc[peers.index])
    monthly = peers.loc[peers.contract.eq(MONTHLY)]
    scores = monthly[["internetService"]].assign(
        tenure=pd.cut(monthly.Tenure, [-1, 12, 24, float("inf")],
                      labels=["First year", "Second year", "After year two"]),
        before=model.predict_proba(monthly)[:, 1],
        after=model.predict_proba(monthly.assign(contract=ANNUAL))[:, 1],
    )
    segments = scores.groupby(["tenure", "internetService"], observed=True).agg(
        count=("before", "size"), before=("before", "mean"), after=("after", "mean")
    )
    segments["drop"] = segments.before - segments.after

    print("\nWhich monthly customers would benefit most from switching to a one-year contract?")
    print("  Ranked by estimated churn reduction among customers who switch.")
    print("  Segment                              Accounts   Churn before → after    Drop")
    for (tenure, internet), row in segments.sort_values("drop", ascending=False).iterrows():
        service = {"No": "no internet", "Fiber_optic": "fiber"}.get(internet, internet)
        label = f"{tenure}, {service}"
        print(f"  {label:36} {row['count']:>5,.0f}      {row.before:5.1%} → {row.after:5.1%}"
              f"     {100 * row['drop']:+5.1f} pp")
    print("  The model assumes the same contract effect on churn odds across segments. "
          "The estimated percentage-point drops vary with starting churn risk.")
    print("  Both comparisons hold the monthly bill and other recorded details fixed. "
          "The contract estimates cover the switch itself. The discount amount and "
          "how many customers would accept it are unknown.")
    print("  These estimates come from historical comparisons. A randomized offer test "
          "can measure how many customers accept and how much churn the offers prevent.")


def main():
    accounts = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    accounts["Tenure"] = pd.to_numeric(accounts.tenure, errors="coerce")
    fields = [*CONTROLS, *SERVICES, BILL]
    accounts = accounts.loc[accounts.churn.isin(["Yes", "No"]), [*fields, "churn"]].dropna()
    with threadpool_limits(limits=1):
        report_support(accounts[fields], accounts.churn.eq("Yes"))
        report_contract(accounts[fields], accounts.churn.eq("Yes"))


if __name__ == "__main__":
    main()
