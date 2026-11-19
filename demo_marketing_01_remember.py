"""Rank outreach prospects and describe shopping segments in the MOOT data."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ["NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES"]
SHORTLIST_SIZE = 10


def load_customers():
    customers = pd.read_csv(DATA, na_values="?", skipinitialspace=True)
    customers.columns = customers.columns.str.strip()
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="raise")
    customers.columns = customers.columns.str.rstrip("+-")
    customers.index = pd.RangeIndex(1, len(customers) + 1, name="record")
    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    return customers


def rank_customers(customers):
    features = customers[
        ["purchases", "CUSTOMER_DAYS", "RECENCY", "MNTTOTAL",
         "NUMWEBVISITSMONTH", "ACCEPTEDCMPOVERALL"]
    ]
    known = customers["RESPONSE"].isin([0, 1])
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    response = pd.Series(index=customers.index, dtype=float)
    response.loc[known] = cross_val_predict(
        model, features.loc[known], customers.loc[known, "RESPONSE"],
        cv=folds, method="predict_proba",
    )[:, 1]
    if (~known).any():
        model.fit(features.loc[known], customers.loc[known, "RESPONSE"])
        response.loc[~known] = model.predict_proba(features.loc[~known])[:, 1]

    eligible = customers.loc[customers["COMPLAIN"].eq(0)].dropna(
        subset=["purchases", "CUSTOMER_DAYS", "RECENCY"]
    ).copy()
    eligible["response"] = response
    priorities = pd.DataFrame({
        "buying often": eligible["purchases"],
        "longer tenure": eligible["CUSTOMER_DAYS"],
        "recent shopping": -eligible["RECENCY"],
        "response likelihood": eligible["response"],
    })
    eligible["priority"] = priorities.rank(pct=True).mean(axis=1)
    shortlist = eligible.nlargest(SHORTLIST_SIZE, "priority")
    print("1. Who should get the first calls or mailings?")
    print(f"Start with these {len(shortlist)} of {len(eligible):,} customers with "
          "no recorded complaint and known shopping and tenure figures.")
    print("The ranking gives equal weight to purchase count, time as a customer, "
          "how recently they shopped, and estimated offer response.")
    print("Record numbers count data rows from 1, excluding the CSV header.")
    print(f"{'Record':>6}  {'Purchases':>9}  {'Days a customer':>15}  "
          f"{'Days since purchase':>19}  {'Estimated response':>18}")
    for record, row in shortlist.iterrows():
        print(f"{record:6d}  {row['purchases']:9.0f}  {row['CUSTOMER_DAYS']:15.0f}  "
              f"{row['RECENCY']:19.0f}  {row['response']:18.0%}")
    auc = roc_auc_score(customers.loc[known, "RESPONSE"], response.loc[known])
    print(f"Historically, {customers.loc[known, 'RESPONSE'].mean():.0%} accepted the offer. "
          f"In held-out checks, the model ranked an accepter above a non-accepter "
          f"{auc:.0%} of the time.")
    print("Response estimates assume the earlier campaign acceptance counts were "
          "available before the offer being predicted. Tenure and shopping activity "
          "are the available signs of loyalty. Future retention and the extra sales "
          "caused by a call or mailing are unknown.")


def describe_segments(customers):
    shopping = customers[["purchases", "RECENCY", "MNTTOTAL", "MNTWINES"]].copy()
    shopping[["MNTTOTAL", "MNTWINES"]] = np.log1p(shopping[["MNTTOTAL", "MNTWINES"]])
    clustering = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               KMeans(n_clusters=4, n_init=20, random_state=42))
    grouped = customers.assign(segment=clustering.fit_predict(shopping))
    groups = sorted(grouped.groupby("segment"), key=lambda pair: pair[1]["MNTTOTAL"].median())
    plans = [
        ("Recent light shoppers", "Use low-cost offers and save calls for stronger prospects."),
        ("Lapsed light shoppers", "Try a small win-back mailing before spending more."),
        ("Active big spenders", "Test a tailored grocery or wine offer based on past purchases."),
        ("Lapsed big spenders", "Test a wine or grocery win-back offer before committing phone time."),
    ]
    print("\n2. Four customer types for campaign planning")
    print("Groups reflect purchase count, time since last purchase, total spending "
          "and wine spending. Figures below are group medians unless marked as rates.")
    for (_, group), (name, plan) in zip(groups, plans):
        channel = group[CHANNELS].sum().idxmax()
        channel_name = dict(zip(CHANNELS, ["web", "catalog", "store"]))[channel]
        print(f"\n{name} | {len(group):,} customers ({len(group) / len(customers):.0%})")
        print(f"  {group['purchases'].median():.0f} purchases, "
              f"{group['RECENCY'].median():.0f} days since last purchase, "
              f"{group['MNTTOTAL'].median():,.0f} total spend, "
              f"{group['MNTWINES'].median():,.0f} wine spend")
        print(f"  Most purchases via {channel_name}. "
              f"Past offer acceptance {group['RESPONSE'].mean():.0%}, "
              f"recorded complaints {group['COMPLAIN'].mean():.1%}.")
        print(f"  {plan}")


def main():
    customers = load_customers()
    with threadpool_limits(limits=1):
        rank_customers(customers)
        describe_segments(customers)


if __name__ == "__main__":
    main()
