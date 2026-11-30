"""Find loyal shoppers and group customers by recorded shopping habits."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = {
    "Web": "NUMWEBPURCHASES",
    "Catalog": "NUMCATALOGPURCHASES",
    "Store": "NUMSTOREPURCHASES",
}


def load_customers():
    data = pd.read_csv(DATA, na_values="?")
    data = data.loc[:, ~data.columns.str.endswith("X")].copy()
    for name in data:
        if name[0].isupper():
            data[name] = pd.to_numeric(data[name], errors="raise")
    data.columns = data.columns.str.rstrip("+-")
    data.index = pd.RangeIndex(1, len(data) + 1, name="record")
    return data


def show_priority_customers(data):
    print("Who are our best customers?")
    print("Start with customers who have no recorded complaint and rank at or above")
    print("the median for both time as a customer and recorded purchases.")
    known = data.dropna(subset=["COMPLAIN", "CUSTOMER_DAYS", "Purchases"])
    tenure_cutoff = known["CUSTOMER_DAYS"].median()
    purchase_cutoff = known["Purchases"].median()
    loyal = known.loc[
        known["COMPLAIN"].eq(0)
        & known["CUSTOMER_DAYS"].ge(tenure_cutoff)
        & known["Purchases"].ge(purchase_cutoff)
    ].copy()
    print(f"{len(loyal):,} of {len(data):,} meet those criteria "
          f"({tenure_cutoff:g}+ days and {purchase_cutoff:g}+ purchases).")
    print("Purchases add up web, catalog and store orders. Deal purchases are")
    print("left out of the sum because they can overlap with those channels.")
    loyal["Loyalty rank"] = (
        known["CUSTOMER_DAYS"].rank(pct=True) + known["Purchases"].rank(pct=True)
    ) / 2
    print("For a small first mailing, prioritize customers in this group who")
    print("responded to the recorded campaign, then rank by tenure and purchases")
    print("with equal weight. Use recency to break ties.")
    shortlist = loyal.loc[loyal["RESPONSE"].eq(1)].sort_values(
        ["Loyalty rank", "RECENCY"], ascending=[False, True]
    )
    print(f"{len(shortlist):,} qualifying customers responded. First {min(10, len(shortlist))}:")
    columns = {
        "CUSTOMER_DAYS": "Days as customer",
        "Purchases": "Purchases",
        "RECENCY": "Days since purchase",
    }
    print(shortlist.head(10)[list(columns)].rename(columns=columns).rename_axis(
        "Record"
    ).to_string())
    print("Record numbers count data rows from 1, excluding the header. The CSV")
    print("has no customer IDs or contact details. Campaign response is historical.")
    return loyal.index


def show_segments(data, loyal_records):
    channels = data[list(CHANNELS.values())].rename(
        columns={column: label for label, column in CHANNELS.items()}
    )
    channel_shares = channels.div(data["Purchases"].replace(0, np.nan), axis=0)
    wine_share = data["MNTWINES"].div(data["MNTTOTAL"].replace(0, np.nan))
    features = channel_shares.copy()
    features["Wine share"] = wine_share
    features["Purchase count"] = np.log1p(data["Purchases"])
    features["Days since purchase"] = data["RECENCY"]

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=4, n_init=20, random_state=42),
    )
    with threadpool_limits(limits=1):
        labels = model.fit_predict(features)

    print("\nWhat types of customers do we have?")
    print("Four groups based on purchases, recency, channel mix and wine spending")
    print("share. Past campaign response and loyalty are reported for each group.")
    typical_purchases = data["Purchases"].median()
    typical_wine_share = wine_share.median()
    for label in pd.Series(labels).value_counts().index:
        group = data.loc[labels == label]
        mix = channel_shares.loc[group.index].mean()
        channel = mix.idxmax()
        purchases = group["Purchases"].median()
        wine = wine_share.loc[group.index].median()
        response = group["RESPONSE"].mean()
        loyal_count = group.index.isin(loyal_records).sum()

        frequency = "Frequent" if purchases >= typical_purchases else "Occasional"
        focus = "wine shoppers" if wine >= typical_wine_share else "shoppers"
        name = f"{frequency} {channel.lower()} {focus}"
        offer = "a wine offer" if focus == "wine shoppers" else "a grocery offer"
        if frequency == "Occasional":
            plan = f"Try {offer} as a low-cost test before committing mail or phone budget."
        else:
            plan = f"Test {offer} with past responders first."
        print(f"\n{name} ({len(group):,} customers)")
        print(f"  Typical customer: {purchases:g} purchases, last shopped "
              f"{group['RECENCY'].median():g} days ago, {wine:.0%} of spend on wine.")
        print(f"  {channel} is the largest channel by average share of orders "
              f"({mix[channel]:.0%}).")
        print(f"  {response:.1%} responded to the recorded campaign. "
              f"{loyal_count:,} meet the priority loyalty criteria.")
        print(f"  Plan: {plan}")


def main():
    data = load_customers()
    data["Purchases"] = data[list(CHANNELS.values())].sum(axis=1, min_count=len(CHANNELS))
    loyal_records = show_priority_customers(data)
    show_segments(data, loyal_records)


if __name__ == "__main__":
    main()
