"""Find priority customers and describe four shopping groups for Sam."""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_customers(filename="Marketing_Analytics.csv"):
    path = Path(__file__).with_name("data") / filename
    customers = pd.read_csv(path, na_values="?")
    customers.index += 2  # CSV line number, including the header.
    return customers


def main():
    customers = load_customers()
    purchases = customers[
        ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
    ].sum(axis=1, min_count=3)
    tenure = customers["CUSTOMER_DAYS+"]
    response = customers["RESPONSE+"]
    spend = customers["MNTTOTAL"]

    shortlist = pd.DataFrame({"purchases": purchases, "tenure": tenure})
    shortlist = shortlist.loc[customers["COMPLAIN-"].eq(0)].dropna()
    shortlist["priority"] = shortlist.rank(pct=True).mean(axis=1)
    shortlist["response"] = response
    first = shortlist.sort_values(
        ["priority", "response"], ascending=False, kind="stable"
    ).head(10)

    print("1. Who are our best customers?")
    print("These are the ten highest-ranked customers with zero recorded complaints.")
    print("We give equal weight to purchase count and time as a customer, using percentile ranks.")
    print("Past campaign response breaks ties. CSV line 1 is the header.")
    print(f"{'CSV line':>8}  {'Purchases':>9}  {'Years with us':>13}  Last campaign")
    for line, row in first.iterrows():
        last_campaign = {0: "No response", 1: "Responded"}.get(row.response, "Unknown")
        print(f"{line:>8}  {row.purchases:>9.0f}  {row.tenure / 365.25:>13.1f}  {last_campaign}")
    print("Purchase count adds web, catalog, and store purchases.")
    print("For a small outreach test, start with those on this list who responded last time.")

    profiles = pd.DataFrame({
        "purchases": purchases,
        "spend": spend,
        "wine": customers["MNTWINES"].div(spend.where(spend.gt(0))),
        "web": customers["NUMWEBPURCHASES+"].div(purchases.where(purchases.gt(0))),
        "response": response,
    })
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        KMeans(n_clusters=4, n_init=20, random_state=42),
    )
    profiles["group"] = model.fit_predict(profiles.drop(columns="response"))
    groups = profiles.groupby("group")
    averages = groups.mean().assign(count=groups.size()).sort_values("spend")

    print("\n2. Four customer types to plan for")
    print("Grouped by purchase count, total spend, wine share, and web purchase share.")
    print("Campaign response rates show past results for each group.")
    plans = [
        ("Occasional grocery shoppers", "Try an everyday grocery offer in a small mailing."),
        ("Occasional wine buyers", "Save phone budget and test a modest wine offer by mail."),
        ("Wine buyers who shop online", "Mail a wine selection they can order online."),
        ("Frequent big spenders", "Give this group first priority for a phone or mail test."),
    ]
    for row, (name, plan) in zip(averages.itertuples(), plans):
        print(f"\n{name} ({row.count:,} customers)")
        print(
            f"They averaged {row.purchases:.1f} purchases and "
            f"{row.spend:,.0f} in spend. Wine was {row.wine:.0%} of spend, web was "
            f"{row.web:.0%} of purchases, and {row.response:.0%} responded."
        )
        print(plan)


if __name__ == "__main__":
    main()
