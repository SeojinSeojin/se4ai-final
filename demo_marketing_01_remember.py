"""Print a customer shortlist and shopping profiles for the marketing team."""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
TENURE, COMPLAINT, RESPONSE = "CUSTOMER_DAYS+", "COMPLAIN-", "RESPONSE+"
SPEND = "MNTTOTAL"


def print_shortlist(customers, purchases):
    eligible = customers.loc[customers[COMPLAINT].eq(0), [TENURE, RESPONSE]].assign(
        purchases=purchases
    ).dropna(subset=[TENURE, "purchases"])
    eligible["score"] = eligible[[TENURE, "purchases"]].rank(pct=True).mean(axis=1)
    best = eligible.sort_values(
        ["score", RESPONSE], ascending=False, kind="stable"
    ).head(10)

    print("Who should we contact first?")
    print("Start with these long-standing, frequent shoppers with no recorded complaint.")
    print("Tenure and purchase count carry equal weight. Past offer response breaks ties.")
    print("An accepted offer is a past response. Tenure is our measure of loyalty.")
    print("CSV line numbers include the header. Use them to find the source records.")
    for row in best.itertuples(name=None):
        line, days, response, count, _ = row
        replied = {1: "yes", 0: "no"}.get(response, "unknown")
        print(f"  Line {line:>4}: {days:.0f} days as a customer, {count:.0f} purchases, "
              f"accepted the recorded offer: {replied}")


def print_segments(customers, purchases):
    features = customers[CHANNELS + [SPEND]]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=4, n_init=10, random_state=42),
    )
    labels = model.fit_predict(features).tolist()

    print("\nWhat types of customers do we have?")
    print("Four groups based on purchase counts by channel and total spending.")
    print("Offer acceptance is the share who accepted the recorded campaign.")
    groups = customers.assign(group=labels, purchases=purchases).groupby("group")
    profiles = [
        ("Light shoppers", "Use low-cost outreach and save phone calls for other groups."),
        ("Web and store regulars", "Try online offers they can also redeem in store."),
        ("Frequent store shoppers", "Try in-store rewards for repeat visits."),
        ("Big-spending catalog shoppers", "Test targeted mail here first."),
    ]
    for label, (name, plan) in zip(groups[SPEND].mean().sort_values().index, profiles):
        group = groups.get_group(label)
        web, catalog, store, spend = group[CHANNELS + [SPEND]].mean()
        print(f"  {name} ({len(group):,} shoppers) | "
              f"{group['purchases'].mean():.1f} purchases on average "
              f"(web {web:.1f}, catalog {catalog:.1f}, store {store:.1f}) | "
              f"average spend {spend:,.0f} | offer acceptance {group[RESPONSE].mean():.1%}")
        print(f"    {plan}")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index = pd.RangeIndex(2, len(customers) + 2)
    purchases = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    print_shortlist(customers, purchases)
    print_segments(customers, purchases)


if __name__ == "__main__":
    main()
