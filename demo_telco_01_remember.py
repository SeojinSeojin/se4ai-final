"""Summarize observed churn and profile customers who stayed."""

from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier


PROFILE = {
    "contract": "Contract",
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    # Tenure is a symbolic MOOT field whose recorded values express months.
    customers["months"] = pd.to_numeric(customers["tenure"], errors="coerce")

    known_tenure = customers.dropna(subset=["months"]).copy()
    tree = DecisionTreeClassifier(max_leaf_nodes=4, min_samples_leaf=300, random_state=42)
    tree.fit(known_tenure[["months"]], known_tenure["left"])
    cutoffs = sorted(int(value) for value in tree.tree_.threshold[tree.tree_.feature >= 0])
    bounds = [-1, *cutoffs, float("inf")]
    bands = [f"{lower + 1}–{upper} months" if upper != float("inf")
             else f"{lower + 1}+ months" for lower, upper in zip(bounds, bounds[1:])]
    known_tenure["tenure band"] = pd.cut(known_tenure["months"], bounds, labels=bands)

    groups = known_tenure.groupby(
        ["contract", "tenure band", "internetService"], observed=True
    )["left"].agg(["sum", "size", "mean"])
    top = groups.loc[groups["size"].ge(100)].nlargest(5, "mean")

    print("1. Which groups have the highest churn rates?")
    print(f"In the supplied snapshot, {customers['left'].sum():,} of {len(customers):,} "
          f"customers left ({customers['left'].mean():.1%}).")
    print("The five highest observed rates among groups of at least 100 customers follow. "
          "Groups combine contract, internet service and tenure bands learned from this file.")
    for (contract, band, internet), (left, size, rate) in top.iterrows():
        print(f"  {contract.replace('_', ' ')}, {band}, {internet.replace('_', ' ')} "
              f"— {rate:.1%} ({left:,.0f} of {size:,.0f} left)")

    stayed = customers.loc[~customers["left"]]
    median = stayed["months"].median()
    print("\n2. What does a typical loyal customer look like?")
    print(f"Among the {len(stayed):,} customers who stayed in this snapshot, "
          f"median tenure was {median:g} months.")
    contracts = stayed["contract"].dropna()
    print(f"One- and two-year contracts together accounted for "
          f"{contracts.isin(['One_year', 'Two_year']).mean():.1%} of recorded contracts.")
    print("Here are the most common answers for each detail, among customers with that detail recorded.")
    for field, label in PROFILE.items():
        shares = stayed[field].value_counts(normalize=True)
        if not shares.empty:
            print(f"  {label} — {shares.index[0].replace('_', ' ')} ({shares.iloc[0]:.1%})")


if __name__ == "__main__":
    main()
