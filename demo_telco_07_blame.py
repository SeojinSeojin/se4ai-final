"""Compare churn by monthly price and streaming subscription."""
import pandas as pd

from demo_telco_01_remember import DATA, SERVICES
from demo_telco_02_remember import BILL
from demo_telco_05_blame import churn_model

STREAMING = ["streamingTV", "streamingMovies"]
CONTROLS = ["TenureMonths", "contract", "paperlessBilling", "paymentMethod",
            "gender", "SeniorCitizen", "partner", "dependents"]


def churn_rates(customers, fields, field, values):
    model = churn_model(fields).fit(customers, customers["churn"].eq("Yes"))
    return [model.predict_proba(customers.assign(**{field: value}))[:, 1].mean()
            for value in values]


def compare_prices(customers):
    # Center prices within exact service bundles to isolate within-bundle variation.
    bills = customers.groupby(list(SERVICES), observed=True)[BILL]
    low = bills.transform("quantile", q=0.25)
    high = bills.transform("quantile", q=0.75)
    typical = bills.transform("median")
    customers = customers.assign(
        bundle=customers[list(SERVICES)].agg("|".join, axis=1),
        PriceDifference=customers[BILL] - typical,
    )
    cheaper, dearer = churn_rates(
        customers, [*CONTROLS, "bundle", "PriceDifference"],
        "PriceDifference", [low - typical, high - typical],
    )

    print("How much does the monthly bill matter for customers with the same services?")
    print(f"  Across {len(customers):,} customers, moving from a lower to a higher typical "
          f"bill within each exact service bundle adds ${(high - low).mean():.2f} per month "
          "on average (25th to 75th percentile).")
    print(f"  Estimated churn moves from {cheaper:.1%} to {dearer:.1%} "
          f"({100 * (dearer - cheaper):+.1f} percentage points), comparing the same "
          "mix of customers with tenure, contract and billing details held fixed.")


def compare_streaming(customers):
    base = [field for field in SERVICES if field not in STREAMING]
    internet = customers["internetService"].isin(["DSL", "Fiber_optic"])
    customers = customers.loc[internet].copy()
    customers["streaming"] = customers[STREAMING].eq("Yes").any(axis=1)
    customers["bundle"] = customers[base].agg("|".join, axis=1)
    groups = customers.groupby("bundle", observed=True)
    customers = customers.loc[groups["streaming"].transform("nunique").eq(2)]
    fields = [*CONTROLS, "bundle", "streaming"]

    bills = customers.groupby(["bundle", "streaming"], observed=True)[BILL].median().unstack()
    premium = customers["bundle"].map(bills[True] - bills[False]).mean()
    without, with_streaming = churn_rates(customers, fields, "streaming", [False, True])
    fixed_without, fixed_with = churn_rates(customers, [*fields, BILL], "streaming", [False, True])

    print("\nDo streaming add-ons help retention, and what about the higher bill?")
    print(f"  Compared {len(customers):,} internet customers in service bundles sold both "
          f"with and without streaming TV or movies. Bundles with streaming typically "
          f"cost about ${premium:.2f} more per month, based on within-bundle median bills.")
    print(f"  With the usual bills, estimated churn was {with_streaming:.1%} with "
          f"streaming versus {without:.1%} without ({100 * (with_streaming - without):+.1f} "
          "percentage points), after adjusting for tenure, contract and customer details.")
    print(f"  At the same monthly bill, estimated churn was {fixed_with:.1%} with "
          f"streaming versus {fixed_without:.1%} without "
          f"({100 * (fixed_with - fixed_without):+.1f} percentage points).")
    print("  The apparent retention benefit at the same bill is small. That estimate relies "
          "on the model because streaming and non-streaming bills often differ.")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].rename(
        columns={"tenure": "TenureMonths"}
    )
    customers = customers.dropna(subset=[*SERVICES, BILL])
    compare_prices(customers)
    compare_streaming(customers)
    print("\nThese are associations in customer records. They cannot tell us how many "
          "customers would stay after a price cut or a streaming offer.")


if __name__ == "__main__":
    main()
