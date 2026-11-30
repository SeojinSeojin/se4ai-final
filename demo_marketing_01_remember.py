"""Print a customer shortlist and shopping segments for Sam."""
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
TENURE = "CUSTOMER_DAYS+"
RESPONSE = "RESPONSE+"


def print_shortlist(customers):
    purchases = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    ranking = pd.DataFrame({"days": customers[TENURE], "purchases": purchases})
    eligible = ranking.loc[customers["COMPLAIN-"].eq(0)].dropna().copy()
    eligible["score"] = ranking.rank(pct=True).loc[eligible.index].mean(axis=1)
    eligible["responded"] = customers[RESPONSE]
    shortlist = eligible.sort_values(["score", "responded"], ascending=False).head(10)

    print("Who are our best customers?")
    print("Start with these customers who have no complaint on record. "
          "Time as a customer and recorded purchases count equally in the ranking. "
          "A past campaign response breaks ties.")
    print("Use the CSV line number to find each record (the header is line 1).")
    print("CSV line | Days as customer | Purchases | Responded to campaign")
    for row in shortlist.itertuples():
        response = {0: "No", 1: "Yes"}.get(row.responded, "Unknown")
        print(f"{row.Index + 2:8} | {row.days:16,.0f} | {row.purchases:9,.0f} | {response}")


def print_segments(customers):
    features = CHANNELS + ["MNTTOTAL"]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=4, n_init=20, random_state=42),
    )
    labels = model.fit_predict(customers[features])
    groups = customers.groupby(labels)
    profiles = groups[features + [RESPONSE]].mean().sort_values("MNTTOTAL")
    plans = [
        ("Occasional shoppers", "Use low-cost outreach and save phone calls for other groups."),
        ("Web and store regulars", "Try a web offer customers can also redeem in store."),
        ("Frequent store shoppers", "Try a store coupon or an in-store wine promotion."),
        ("High-spending catalog shoppers", "Give this group first pick of the catalog mailing budget."),
    ]

    print(f"\nWhat customer types can we plan for? ({len(customers):,} customers)")
    print("The four groups reflect purchase counts by channel and recorded spending.")
    print(f"Across all customers, {customers[RESPONSE].mean():.0%} responded to the recorded campaign.")
    for (label, profile), (name, plan) in zip(profiles.iterrows(), plans):
        count = len(groups.indices[label])
        web, catalog, store = profile[CHANNELS]
        print(f"\n{name} ({count:,} customers, {count / len(customers):.0%})")
        print(f"  Per customer on average, {web:.1f} web, {catalog:.1f} catalog and "
              f"{store:.1f} store purchases, with {profile['MNTTOTAL']:,.0f} in recorded spending.")
        print(f"  {profile[RESPONSE]:.0%} responded to the recorded campaign. {plan}")
    print("\nCampaign response and tenure describe past behavior. "
          "Use a small test before committing the full budget.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
