"""Rank customers and describe four marketing segments from the MOOT CSV."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]


def load_customers():
    customers = pd.read_csv(DATA, na_values=["?"], dtype=str)
    customers.index = pd.RangeIndex(1, len(customers) + 1, name="record")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    numeric = [name for name in customers if name[0].isupper()]
    customers[numeric] = customers[numeric].apply(pd.to_numeric)
    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    return customers


def print_shortlist(customers):
    eligible = customers.loc[
        customers["COMPLAIN-"].eq(0)
        & customers["CUSTOMER_DAYS+"].notna()
        & customers["purchases"].notna()
    ].copy()
    eligible["priority"] = eligible[["CUSTOMER_DAYS+", "purchases"]].rank(
        pct=True
    ).mean(axis=1)
    shortlist = eligible.sort_values(
        ["priority", "RESPONSE+", "RECENCY", "record"],
        ascending=[False, False, True, True],
    ).head(10)

    print("WHO SHOULD WE CONTACT FIRST?")
    print("Start with the customers below. All have zero recorded complaints.")
    print("Tenure and purchase count carry equal weight. Past campaign response")
    print("and a more recent purchase break ties, in that order.")
    print("Purchases combine web, catalog and store counts. Record 1 is the")
    print("first customer after the CSV header.")
    print(f"\n{'Record':>7} {'Tenure (days)':>14} {'Purchases':>10} {'Last campaign':>14}")
    for record, row in shortlist.iterrows():
        response = {0: "No", 1: "Yes"}.get(row["RESPONSE+"], "Unknown")
        print(f"{record:>7} {row['CUSTOMER_DAYS+']:>14.0f} "
              f"{row['purchases']:>10.0f} {response:>14}")
    print(f"\n{len(eligible):,} of {len(customers):,} customers had zero recorded "
          "complaints and enough data to rank.")
    print("This list reflects buying and tenure to date. Future response and retention are untested.")


def print_segments(customers):
    features = pd.DataFrame({
        "purchase count": customers["purchases"],
        "total spend": np.log1p(customers["MNTTOTAL"]),
        "days since purchase": customers["RECENCY"],
        "tenure": customers["CUSTOMER_DAYS+"],
    })
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=4, n_init=20, random_state=42),
    )
    with threadpool_limits(limits=1):
        groups = customers.assign(segment=model.fit_predict(features)).groupby("segment")
    profiles = groups[["purchases", "MNTTOTAL", "RECENCY", "CUSTOMER_DAYS+"]].median()
    profiles["RESPONSE+"] = groups["RESPONSE+"].mean()
    profiles["size"] = groups.size()

    print("\nFOUR CUSTOMER TYPES TO PLAN FOR")
    print("Groups reflect purchase count, spending, time since last purchase and tenure.")
    print("Typical figures are group medians. Response rates use known last-campaign outcomes.")
    by_spend = profiles.sort_values("MNTTOTAL", ascending=False)
    high_spend = by_spend.iloc[:2].sort_values("CUSTOMER_DAYS+", ascending=False)
    low_spend = by_spend.iloc[2:].sort_values("RECENCY")
    plans = [
        ("Longtime high spenders", "Give this group first consideration for a small phone test."),
        ("Newer high spenders", "Test a mailed offer that encourages another purchase."),
        ("Recent light shoppers", "Test a low-cost offer to build buying frequency."),
        ("Lapsed light shoppers", "Hold back paid outreach or try a small win-back test."),
    ]
    for (name, plan), (_, row) in zip(plans, pd.concat([high_spend, low_spend]).iterrows()):
        print(f"\n{name}")
        print(f"{row['size']:.0f} customers | {row['purchases']:.0f} purchases | "
              f"{row['MNTTOTAL']:,.0f} total spend | {row['RECENCY']:.0f} days since purchase | "
              f"{row['CUSTOMER_DAYS+']:,.0f} days with us | {row['RESPONSE+']:.0%} responded")
        print(plan)


def main():
    customers = load_customers()
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
