"""Rank established shoppers and describe shopping patterns for Sam."""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = {
    "NUMWEBPURCHASES": "online",
    "NUMCATALOGPURCHASES": "catalog",
    "NUMSTOREPURCHASES": "in-store",
}


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    customers = customers.rename(columns=lambda name: name.rstrip("+-"))
    numeric = [name for name in customers if name[0].isupper()]
    customers[numeric] = customers[numeric].apply(pd.to_numeric)
    # The file has no customer ID. Use the original 1-based CSV line number.
    customers.index = customers.index + 2
    return customers.assign(
        Purchases=customers[list(CHANNELS)].sum(axis=1, min_count=len(CHANNELS))
    )


def show_priority_list(customers):
    eligible = customers.loc[customers["COMPLAIN"].eq(0)].dropna(
        subset=["Purchases", "CUSTOMER_DAYS"]
    )
    scores = eligible[["Purchases", "CUSTOMER_DAYS"]].rank(pct=True).mean(axis=1)
    shortlist = eligible.assign(Score=scores).sort_values(
        ["Score", "RESPONSE", "RECENCY"], ascending=[False, False, True]
    ).head(10)
    print("1. Who are our best customers?")
    print(
        "Start with these shoppers. They have zero recorded complaints. We give equal "
        "weight to how often they bought and how long they have been customers, "
        "compared with other eligible shoppers."
    )
    print("Past campaign response and more recent shopping break ties.")
    print("For a response-focused pilot, prioritize shoppers marked Yes within this list.")
    print("CSV line numbers identify records for lookup. The file has no customer IDs.")
    report = shortlist.rename(columns={
        "CUSTOMER_DAYS": "Customer days",
        "RECENCY": "Days since purchase",
        "RESPONSE": "Responded last time",
    })
    report["Responded last time"] = report["Responded last time"].map(
        {1: "Yes", 0: "No"}
    ).fillna("Unknown")
    report.index.name = "CSV line"
    print(report[["Purchases", "Customer days", "Days since purchase",
                  "Responded last time"]].to_string())
    print("Tenure and past response describe history. Future retention and response are unknown.")


def show_segments(customers):
    # Channel counts already capture frequency. Deal purchases can overlap them.
    features = customers[[*CHANNELS, "NUMDEALSPURCHASES"]]
    segmenter = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=4, n_init=20, random_state=42),
    )
    groups = customers.groupby(segmenter.fit_predict(features))
    profiles = groups.mean(numeric_only=True).sort_values("Purchases")
    baseline = customers["RESPONSE"].mean()
    print("\n2. What types of customers do we have?")
    print("Four groups based on how often they shop through each channel and use deals.")
    print(f"Across all customers, {baseline:.1%} responded to the last campaign.")
    most_deals = profiles["NUMDEALSPURCHASES"].idxmax()
    most_catalog = profiles["NUMCATALOGPURCHASES"].idxmax()
    for i, (label, profile) in enumerate(profiles.iterrows()):
        count = groups.size()[label]
        channel = CHANNELS[profile[list(CHANNELS)].idxmax()]
        if i == 0:
            name = "Occasional shoppers"
            plan = "Try a low-cost return offer before committing mail or phone budget."
        elif label == most_deals:
            name = "Deal-driven regulars"
            plan = "Test a coupon with a minimum basket size."
        elif label == most_catalog:
            name = "Catalog-friendly frequent shoppers"
            plan = "Test a curated grocery and wine mailer with a small batch."
        else:
            name = f"{channel.capitalize()} frequent shoppers"
            plan = f"Test a repeat-purchase offer redeemable {channel}."

        print(f"\n{name} | {count:,} customers ({count / len(customers):.0%})")
        print(
            f"  On average: {profile['Purchases']:.1f} purchases "
            f"({profile['NUMSTOREPURCHASES']:.1f} in-store, "
            f"{profile['NUMWEBPURCHASES']:.1f} online, "
            f"{profile['NUMCATALOGPURCHASES']:.1f} catalog), "
            f"with {profile['NUMDEALSPURCHASES']:.1f} deal purchases."
        )
        print(
            f"  Typical tenure: {groups['CUSTOMER_DAYS'].median()[label]:,.0f} days. "
            f"Last campaign response: {profile['RESPONSE']:.1%}."
        )
        print(f"  {plan}")


def main():
    customers = load_customers()
    show_priority_list(customers)
    show_segments(customers)


if __name__ == "__main__":
    main()
