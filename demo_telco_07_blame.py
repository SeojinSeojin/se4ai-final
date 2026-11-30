"""Estimate churn differences for monthly prices and streaming add-ons."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
STREAMING = ["streamingTV", "streamingMovies"]
BASE_SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
]
ACCOUNT = [
    "gender", "SeniorCitizen", "partner", "dependents",
    "paperlessBilling", "paymentMethod",
]
MIN_PER_GROUP = 5


def add_bundle(customers, services):
    """Use a joint service and contract category so comparisons stay within it."""
    return customers.assign(
        bundle=customers.groupby([*services, "contract"], dropna=False).ngroup()
    )


def churn_comparison(customers, feature, lower, upper):
    """Average both predictions over the same accounts, with bootstrap intervals."""
    transform = ColumnTransformer([
        ("categories", OneHotEncoder(), ["bundle", *ACCOUNT]),
        ("tenure", SplineTransformer(n_knots=5), ["tenure"]),
        ("comparison", StandardScaler(), [feature]),
    ])
    observed = transform.fit_transform(customers)
    low = transform.transform(customers.assign(**{feature: lower}))
    high = transform.transform(customers.assign(**{feature: upper}))
    churn = customers["churn"].eq("Yes").to_numpy()
    model = LogisticRegression(C=10, max_iter=1000, solver="liblinear")

    def rates(rows):
        model.fit(observed[rows], churn[rows])
        return [100 * matrix_rate(model, matrix) for matrix in (low, high)]

    rows = np.arange(len(customers))
    low_rate, high_rate = rates(rows)
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(200):
        sampled = rng.choice(rows, size=len(rows), replace=True)
        bootstrap_low, bootstrap_high = rates(sampled)
        differences.append(bootstrap_high - bootstrap_low)
    interval = np.percentile(differences, [2.5, 97.5])
    return low_rate, high_rate, interval


def matrix_rate(model, matrix):
    return model.predict_proba(matrix)[:, 1].mean()


def print_comparison(label, result):
    low, high, (left, right) = result
    print(f"  {label}: {low:.1f}% vs. {high:.1f}% estimated churn.")
    print(f"  Difference: {high - low:+.1f} percentage points "
          f"(95% bootstrap interval {left:+.1f} to {right:+.1f}).")
    if left <= 0 <= right:
        print("  The estimated difference is small enough that the data are "
              "consistent with churn going up or down.")
    elif left > 0:
        print("  Customers in the second group were more likely to leave.")
    else:
        print("  Customers in the second group were less likely to leave.")


def monthly_price(customers):
    priced = add_bundle(customers, [*BASE_SERVICES, *STREAMING])
    bills = priced.groupby("bundle")[BILL]
    priced = priced.assign(
        low=bills.transform("quantile", q=0.25),
        high=bills.transform("quantile", q=0.75),
        midpoint=bills.transform("median"),
    )
    priced = priced.loc[
        bills.transform("size").ge(2 * MIN_PER_GROUP) & priced.high.gt(priced.low)
    ].copy()
    priced["relative_bill"] = priced[BILL] - priced.midpoint
    print("\n1. How much does the monthly bill matter for the same services?")
    print(f"  Compared {len(priced):,} customers within {priced.bundle.nunique()} "
          "service and contract groups, including their streaming choices.")
    print(f"  Comparing a typical lower bill with a typical higher bill in each group "
          f"gave a difference of ${(priced.high - priced.low).mean():.2f} per month "
          "on average.")
    print_comparison("Lower vs. higher monthly bill", churn_comparison(
        priced, "relative_bill", priced.low - priced.midpoint, priced.high - priced.midpoint
    ))


def streaming(customers):
    online = customers.loc[customers.internetService.ne("No")]
    online = add_bundle(online, BASE_SERVICES)
    online["has_streaming"] = online[STREAMING].eq("Yes").any(axis=1).astype(int)
    bills = online.groupby(["bundle", "has_streaming"])[BILL]
    counts = bills.size().unstack(fill_value=0)
    eligible = counts.index[counts.min(axis=1).ge(MIN_PER_GROUP)]
    matched = online.loc[online.bundle.isin(eligible)]
    medians = bills.median().unstack().loc[eligible]
    premium = matched.bundle.map(medians[1] - medians[0]).mean()

    overlap_rows = 0
    usable_groups = 0
    for _, group in matched.groupby("bundle"):
        no_addon = group.loc[group.has_streaming.eq(0), BILL]
        addon = group.loc[group.has_streaming.eq(1), BILL]
        lower = max(no_addon.min(), addon.min())
        upper = min(no_addon.max(), addon.max())
        counts_at_similar_bills = [
            prices.between(lower, upper).sum() for prices in (no_addon, addon)
        ]
        overlap_rows += sum(counts_at_similar_bills)
        usable_groups += min(counts_at_similar_bills) >= MIN_PER_GROUP

    print("\n2. Do streaming add-ons improve retention at the prices customers paid?")
    print(f"  Compared {len(matched):,} internet customers within {len(eligible)} "
          "groups with the same other services and contract.")
    print(f"  Customers with TV streaming, movie streaming or both paid "
          f"${premium:.2f} more per month based on the groups' median bills.")
    print_comparison("No streaming vs. any streaming at prevailing prices",
                     churn_comparison(matched, "has_streaming", 0, 1))
    print(f"  {overlap_rows:,} customers fell in price ranges shared by both "
          f"streaming groups within their service and contract group. "
          f"{usable_groups} groups had at least {MIN_PER_GROUP} customers on each side "
          "in those shared ranges.")
    print("  The data cannot reliably separate the value of streaming from its price.")


def main():
    # The historical total accumulates with tenure. Use the current monthly bill.
    columns = [BILL, "churn", "tenure", "contract", *BASE_SERVICES, *STREAMING, *ACCOUNT]
    customers = pd.read_csv(DATA, usecols=columns, na_values=["?"])
    customers[BILL] = pd.to_numeric(customers[BILL], errors="coerce")
    customers = customers.dropna(subset=columns)
    customers = customers.loc[customers.churn.isin(["Yes", "No"])]
    print(f"Customer churn and monthly bills | {len(customers):,} usable accounts")
    monthly_price(customers)
    streaming(customers)
    print("\nEstimates account for tenure, household characteristics and billing setup.")
    print("These are historical comparisons. They do not establish how churn would "
          "change after a price cut or a streaming offer.")


if __name__ == "__main__":
    main()
