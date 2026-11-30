"""Print a customer shortlist and marketing segments from the retailer's CSV."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ["NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES"]


def load_customers(path=DATA):
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    customers.columns = customers.columns.str.rstrip("+-")
    customers.index = pd.RangeIndex(2, len(customers) + 2, name="CSV row")
    return customers


def main():
    customers = load_customers()

    # Deal purchases can overlap with channel purchases.
    purchases = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    shortlist = pd.DataFrame({
        "Days as customer": customers["CUSTOMER_DAYS"],
        "Purchases": purchases,
    }).loc[customers["COMPLAIN"].eq(0)].dropna()
    score = shortlist.rank(pct=True).mean(axis=1)
    best = shortlist.loc[score.nlargest(10).index].copy()
    best["Responded to campaign"] = (
        customers.loc[best.index, "RESPONSE"].map({0: "No", 1: "Yes"}).fillna("Unknown")
    )

    print("Who are our best customers?")
    print("These 10 customers had no recorded complaints. We ranked them by")
    print("days as a customer and purchases, giving each measure equal weight.")
    print("CSV row numbers include the header as row 1.")
    print(best.to_string())
    print("For a small outreach test, start with the customers on this list who responded before.")

    habits = pd.DataFrame({
        "Purchases": purchases,
        "Days since purchase": customers["RECENCY"],
        "Wine spend": customers["MNTWINES"],
        "Other spend": customers["MNTTOTAL"] - customers["MNTWINES"],
    })
    features = habits.copy()
    spend = ["Wine spend", "Other spend"]
    features[spend] = np.log1p(features[spend])
    scaled = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(features))
    groups = KMeans(n_clusters=4, n_init=20, random_state=42).fit_predict(scaled)

    profiles = habits.assign(Group=groups).groupby("Group").median()
    # Name each group using its typical spending and time since last purchase.
    high = profiles[spend].sum(axis=1).nlargest(2).index
    low = profiles.index.difference(high)
    names = {}
    for tiers, labels in [
        (high, ("Active big baskets", "Lapsed big baskets")),
        (low, ("Active light shoppers", "Lapsed light shoppers")),
    ]:
        names.update(zip(profiles.loc[tiers, "Days since purchase"].sort_values().index, labels))
    plans = {
        "Active big baskets": "Start with a wine or grocery bundle.",
        "Lapsed big baskets": "Test a win-back offer by mail before committing phone time.",
        "Active light shoppers": "Test a low-cost offer tied to everyday groceries.",
        "Lapsed light shoppers": "Use a small mail test and reserve phone time for stronger leads.",
    }
    print("\nWhat customer types can we plan for?")
    print("Groups reflect purchase frequency, days since last purchase, and wine")
    print("and other spending. 'Lapsed' means less recent within a spending tier.")
    print("Campaign response is the observed share among customers with a recorded outcome.")
    for group, name in names.items():
        members = groups == group
        typical = profiles.loc[group]
        response = customers.loc[members, "RESPONSE"].mean()
        print(
            f"\n{name} ({members.sum():,} customers, {response:.1%} campaign response)\n"
            f"  Typical customer had {typical['Purchases']:g} purchases, last bought "
            f"{typical['Days since purchase']:g} days ago, and spent "
            f"{typical['Wine spend']:,.0f} on wine and {typical['Other spend']:,.0f} on other items.\n"
            f"  {plans[name]}"
        )


if __name__ == "__main__":
    main()
