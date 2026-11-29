"""Find priority customers and shopping segments in Sam's customer file."""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


CHANNELS = ["Web", "Catalog", "Store"]


def cluster_rows(features, *preprocessing):
    model = make_pipeline(
        *preprocessing,
        KMeans(n_clusters=4, n_init=20, random_state=42),
    )
    with threadpool_limits(limits=1):
        return model.fit_predict(features)


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    data = pd.read_csv(path, na_values="?")
    customers = data.rename(columns={
        "NUMWEBPURCHASES+": "Web",
        "NUMCATALOGPURCHASES+": "Catalog",
        "NUMSTOREPURCHASES+": "Store",
        "CUSTOMER_DAYS+": "Tenure",
        "COMPLAIN-": "Complained",
        "ACCEPTEDCMPOVERALL": "Past offers accepted",
        "RESPONSE+": "Responded",
        "RECENCY": "Days since purchase",
        "MNTTOTAL": "Total spend",
        "MNTWINES": "Wine spend",
    })
    customers["CSV line"] = customers.index + 2
    customers["Purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))

    eligible = customers.loc[customers["Complained"].eq(0)].dropna(
        subset=["Tenure", "Purchases"]
    ).copy()
    eligible["Priority"] = eligible[["Tenure", "Purchases"]].rank(pct=True).mean(axis=1)
    shortlist = eligible.sort_values(
        ["Priority", "Past offers accepted", "Days since purchase", "CSV line"],
        ascending=[False, False, True, True],
    ).head(10)

    print("1. Best customers for a small mail or phone pilot")
    print(f"{len(eligible):,} of {len(customers):,} had no recorded complaint "
          "and had both tenure and purchase counts.")
    print("The shortlist gives equal weight to time as a customer and number of "
          "purchases. Past offer acceptances and recency break ties.")
    print("Deal purchases can overlap with channel counts. The purchase count "
          "adds web, catalog and store purchases only.")
    print("Use the CSV line to look up each record. The header is line 1.")
    print(shortlist[["CSV line", "Tenure", "Purchases", "Past offers accepted"]]
          .rename(columns={"Tenure": "Days as customer"}).to_string(index=False))
    print(f"Recorded campaign response was {shortlist['Responded'].mean():.0%} "
          f"on this shortlist versus {customers['Responded'].mean():.0%} overall. "
          "These are past results. Track orders and responses in a small pilot.")

    features = CHANNELS + ["Total spend", "Wine spend", "Days since purchase"]
    customers["Group"] = cluster_rows(
        customers[features],
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )

    print("\n2. Four customer types and what to try")
    print("Groups use purchase channels, spending and recency. "
          "Campaign response is shown afterward to help plan outreach.")
    groups = customers.groupby("Group")
    plans = [
        ("Recent light shoppers", "Try a grocery offer at checkout before paying for mail."),
        ("Lapsed light shoppers", "Save the phone budget. Try a low-cost win-back offer."),
        ("Regular multichannel shoppers", "Test a grocery-and-wine bundle by mail."),
        ("High-spend wine shoppers", "Start with a wine offer in the first mail test."),
    ]
    by_spend = groups["Total spend"].median().sort_values().index
    for group_id, (name, plan) in zip(by_spend, plans):
        group = groups.get_group(group_id)
        typical = group[features].median()
        print(f"{name} — {len(group):,} customers ({len(group) / len(customers):.0%}) "
              f"| median purchases by channel: "
              f"{typical['Web']:g} web, {typical['Catalog']:g} catalog, "
              f"{typical['Store']:g} store")
        print(f"  Median spend {typical['Total spend']:,.0f} total, "
              f"{typical['Wine spend']:,.0f} on wine. Median time since purchase "
              f"{typical['Days since purchase']:g} days. "
              f"Recorded campaign response {group['Responded'].mean():.0%}.")
        print(f"  {plan}")


if __name__ == "__main__":
    main()
