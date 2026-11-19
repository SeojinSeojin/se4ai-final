"""Print a customer shortlist and four marketing segments from the MOOT CSV."""

import os
from pathlib import Path

# This small dataset does not benefit from a large OpenMP thread pool.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
COLUMNS = CHANNELS + [
    "CUSTOMER_DAYS+", "RECENCY", "COMPLAIN-", "MNTTOTAL", "MNTWINES", "RESPONSE+",
]
SHORTLIST_SIZE = 15


def load_customers():
    # Select numeric fields by their MOOT headers, including the goal suffixes.
    data = pd.read_csv(DATA, usecols=COLUMNS, dtype=float, na_values="?")
    customers = pd.DataFrame(
        {
            "tenure": data["CUSTOMER_DAYS+"],
            "purchases": data[CHANNELS].sum(axis=1, min_count=len(CHANNELS)),
            "recency": data["RECENCY"],
            "complaint": data["COMPLAIN-"],
            "spend": data["MNTTOTAL"],
            "wine_share": data["MNTWINES"] / data["MNTTOTAL"].where(data["MNTTOTAL"] > 0),
            "responded": data["RESPONSE+"],
        }
    )
    # Deal purchases can also occur in a sales channel, so count channels alone.
    remote_purchases = data[CHANNELS[:2]].sum(axis=1, min_count=2)
    customers["remote_share"] = remote_purchases / customers["purchases"].where(
        customers["purchases"] > 0
    )
    customers.index = pd.RangeIndex(1, len(customers) + 1, name="record")
    return customers


def print_shortlist(customers):
    eligible = customers.loc[customers["complaint"].eq(0)].dropna(
        subset=["tenure", "purchases", "recency"]
    ).copy()
    print("1. Who are our best customers?")
    print("Start with customers who have no recorded complaint. Give equal weight to")
    print("longer tenure, more purchases and a more recent last purchase.")
    print("The score averages their percentile ranks on those three measures.")
    if eligible.empty:
        print("No customers have enough recorded information to rank.")
        return

    measures = eligible[["tenure", "purchases", "recency"]].copy()
    measures["recency"] = -measures["recency"]
    eligible["score"] = measures.rank(pct=True).mean(axis=1) * 100
    shortlist = eligible.sort_values(
        ["score", "purchases", "recency", "tenure"],
        ascending=[False, False, True, False],
        kind="stable",
    ).head(SHORTLIST_SIZE)
    print(f"Top {len(shortlist)} of {len(eligible):,} eligible customers.")
    print("Record 1 is the first data row after the header. Match these records to")
    print("your customer list before mailing or calling.")
    print(f"{'Record':>6} {'Tenure days':>12} {'Purchases':>10} "
          f"{'Days since buy':>15} {'Past response':>14} {'Score':>7}")
    for row in shortlist.itertuples():
        response = {0: "No", 1: "Yes"}.get(row.responded, "Unknown")
        print(f"{row.Index:6} {row.tenure:12.0f} {row.purchases:10.0f} "
              f"{row.recency:15.0f} {response:>14} {row.score:7.1f}")


def print_segments(customers):
    features = pd.DataFrame(
        {
            "spend": np.log1p(customers["spend"]),
            "remote_share": customers["remote_share"],
            "wine_share": customers["wine_share"],
        }
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=4, random_state=42, n_init=20),
    )
    groups = customers.groupby(model.fit_predict(features))
    profiles = groups[["spend", "purchases", "wine_share", "remote_share", "responded"]].mean()
    profiles["size"] = groups.size()
    profiles = profiles.sort_values("spend", ascending=False)

    print("\n2. Four customer types to plan for")
    print("The groups use total spend, the share of purchases through web or catalog,")
    print("and wine's share of total spend. Spend, purchases and shares below are averages.")
    print("Past campaign response describes each group. Future response and retention")
    print("would need to be measured after outreach.")

    higher_spend = profiles.iloc[:2].sort_values("wine_share", ascending=False)
    lower_spend = profiles.iloc[2:].sort_values("wine_share", ascending=False)
    descriptions = [
        ("Wine regulars", "Test a small mailing with a curated wine selection."),
        ("Big-basket shoppers", "Test a grocery-and-wine bundle in a catalog mailing."),
        ("Occasional wine buyers", "Try a low-cost in-store wine offer."),
        ("Light grocery shoppers", "Use an in-store grocery offer and reserve calls for the shortlist."),
    ]
    ordered = pd.concat([higher_spend, lower_spend])
    for group, (name, action) in zip(ordered.itertuples(), descriptions):
        print(f"\n{name} ({group.size:,} customers, {group.size / len(customers):.0%})")
        print(f"  Spend {group.spend:,.0f} | {group.purchases:.1f} purchases | "
              f"{group.wine_share:.0%} of spend on wine | "
              f"{group.remote_share:.0%} of purchases through web or catalog")
        print(f"  Past campaign response {group.responded:.1%}. {action}")


def main():
    customers = load_customers()
    print(f"Customer marketing review ({len(customers):,} records)\n")
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
