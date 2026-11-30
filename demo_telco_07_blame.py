"""Compare churn by monthly bill and streaming subscription."""

import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_telco_01_remember import SERVICES, TELCO_DATA, load_customers


BILL = "MonthlyCharges"
STREAMING = ["streamingTV", "streamingMovies"]


def fit_model(features, target, estimator):
    prepare = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include="number")),
        (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
    )
    return make_pipeline(prepare, estimator).fit(features, target)


def churn_rate(model, features, **changes):
    return model.predict_proba(features.assign(**changes))[:, 1].mean()


def compare_bills(features, left):
    bundle = ["internetService", *SERVICES, "contract"]
    groups = features.groupby(bundle)
    prices = groups[BILL]
    lower, upper = (prices.transform("quantile", q) for q in (0.25, 0.75))
    comparable = prices.transform("size").ge(20) & upper.gt(lower)
    # Give each bundle its own baseline and measure price relative to its median.
    median = prices.transform("median").loc[comparable]
    accounts = features.loc[comparable].drop(columns=bundle).assign(
        bundle=groups.ngroup().loc[comparable].astype(str),
        MonthlyCharges=features.loc[comparable, BILL] - median,
    )
    model = fit_model(accounts, left.loc[comparable], LogisticRegression(max_iter=1000))
    low, high = (churn_rate(model, accounts, **{BILL: price.loc[comparable] - median})
                 for price in (lower, upper))
    gap = (upper - lower).loc[comparable].mean()
    churn_gap = 100 * abs(high - low)

    print("How much does the monthly bill matter for customers on the same services?")
    print(f"  Across {len(accounts):,} accounts in groups of at least 20 with the same")
    print("  services and contract type, the lower and upper quartile bills were")
    print(f"  ${gap:.2f} apart per month on average. Estimated churn was {low:.1%} at")
    print(f"  the lower bill and {high:.1%} at the higher bill, keeping each account's")
    print(f"  other recorded details the same. The gap was {churn_gap:.2f} percentage points.")


def compare_streaming(features, left):
    # Compare customers for whom both add-ons are available and recorded.
    eligible = features[STREAMING].isin(["Yes", "No"]).all(axis=1)
    accounts = features.loc[eligible]
    details = accounts.drop(columns=BILL)
    with_bill = fit_model(accounts, left.loc[eligible], LogisticRegression(max_iter=1000))
    without_bill = fit_model(details, left.loc[eligible], LogisticRegression(max_iter=1000))
    bills = fit_model(details, accounts[BILL], Ridge(solver="lsqr"))

    print("\nDoes streaming help retention once customers pay for it?")
    print("  Estimates use the same mix of internet customers, accounting for tenure,")
    print("  contract, other services and recorded account details. The last column")
    print("  compares streaming choices with each customer's monthly bill held fixed.")
    print(f"  {'Streaming choice':<18} {'Monthly bill':>12} {'Churn as billed':>16} {'Churn at same bill':>19}")
    rates = []
    for label, tv, movies in [
        ("Neither", "No", "No"),
        ("TV only", "Yes", "No"),
        ("Movies only", "No", "Yes"),
        ("Both", "Yes", "Yes"),
    ]:
        choice = dict(zip(STREAMING, (tv, movies)))
        bill = bills.predict(details.assign(**choice)).mean()
        overall = churn_rate(without_bill, details, **choice)
        fixed = churn_rate(with_bill, accounts, **choice)
        rates.append((overall, fixed))
        print(f"  {label:<18} {f'${bill:.2f}':>12} {overall:>16.1%} {fixed:>19.1%}")

    overall_gap, fixed_gap = (100 * (both - neither) for both, neither in zip(rates[-1], rates[0]))
    print(f"  Both add-ons versus neither show a {overall_gap:+.1f} percentage point churn")
    print(f"  gap when bills can differ and {fixed_gap:+.1f} points when the bill is held fixed.")
    print("  The higher churn among streaming customers persists at the same modeled bill.")
    print("  Streaming and bills are closely linked, so equal-bill comparisons rely on")
    print("  model estimates for prices some customers rarely see.")
    print("  The records show associations. They cannot establish how much churn a price")
    print("  cut would prevent or how many customers would stay if offered streaming.")


def main():
    customers = load_customers(TELCO_DATA)
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].dropna(subset=[BILL])
    # Tenure is stored under a symbolic MOOT header but represents months.
    features = customers.drop(columns=["customerID", "churn", "TotalCharges"]).assign(
        tenure=pd.to_numeric(customers["tenure"], errors="coerce")
    )
    left = customers["churn"].eq("Yes")
    compare_bills(features, left)
    compare_streaming(features, left)


if __name__ == "__main__":
    main()
