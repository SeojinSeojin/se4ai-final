"""Print a customer shortlist and shopping segments for the marketing team."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = {
    "web": "NUMWEBPURCHASES+",
    "catalog": "NUMCATALOGPURCHASES+",
    "store": "NUMSTOREPURCHASES+",
}
TENURE = "CUSTOMER_DAYS+"
COMPLAINT = "COMPLAIN-"
RESPONSE = "RESPONSE+"
RECENCY = "RECENCY"
SPEND = "MNTTOTAL"


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="raise")
    # The file has no customer ID. Row 1 is the first record after the header.
    customers.index = pd.RangeIndex(1, len(customers) + 1, name="CSV record")
    customers["purchases"] = customers[list(CHANNELS.values())].sum(
        axis=1, min_count=len(CHANNELS)
    )
    return customers


def print_shortlist(customers):
    eligible = customers.loc[customers[COMPLAINT].eq(0)].dropna(
        subset=[TENURE, "purchases"]
    ).copy()
    eligible["priority"] = eligible[[TENURE, "purchases"]].rank(pct=True).mean(axis=1)
    shortlist = eligible.sort_values(
        ["priority", RESPONSE, RECENCY, TENURE, "purchases"],
        ascending=[False, False, True, False, False],
    ).head(10)

    print("1. Best customers to consider for mail or phone")
    print(f"{len(eligible):,} of {len(customers):,} have zero recorded complaints "
          "and complete tenure and purchase counts.")
    print("The shortlist gives equal weight to tenure and purchase-count rank. "
          "Past campaign response and a more recent purchase break ties.")
    print("Purchase counts add web, catalog and store purchases.")
    print("The CSV has no customer IDs. Record 1 is the first row after the header.")
    print()
    table = shortlist[[TENURE, "purchases", RECENCY, RESPONSE]].rename(columns={
        TENURE: "Days as customer",
        "purchases": "Purchases",
        RECENCY: "Days since purchase",
        RESPONSE: "Last campaign",
    })
    table["Last campaign"] = table["Last campaign"].map({0: "No", 1: "Yes"}).fillna("Unknown")
    for column in ["Days as customer", "Purchases", "Days since purchase"]:
        table[column] = table[column].astype("Int64")
    print(table.reset_index().to_string(index=False))
    print(f"{shortlist[RESPONSE].eq(1).sum()} of these {len(shortlist)} customers "
          "accepted the last campaign.")
    print("Tenure and past activity are signs of loyalty. Future purchases, "
          "response and retention are unknown.")


def print_segments(customers):
    features = customers[[*CHANNELS.values(), SPEND, RECENCY]].copy()
    # Compress skewed spending and counts before putting features on comparable scales.
    counts_and_spend = [*CHANNELS.values(), SPEND]
    features[counts_and_spend] = np.log1p(features[counts_and_spend])
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=4, n_init=20, random_state=42),
    )
    groups = customers.groupby(model.fit_predict(features))
    profiles = groups[[*CHANNELS.values(), SPEND, RECENCY, "purchases"]].median()
    profiles["customers"] = groups.size()
    profiles["response"] = groups[RESPONSE].mean()
    by_spend = profiles.sort_values(SPEND)
    lighter = by_spend.iloc[:2].sort_values(RECENCY)
    heavier = by_spend.iloc[2:].sort_values(RECENCY)

    print("\n2. Four shopping types and how to reach them")
    print("The groups use shopping channel counts, spending and days since last purchase.")
    print("Figures are medians except for segment size and last-campaign acceptance rate.")
    print(f"Across all customers, {customers[RESPONSE].mean():.1%} accepted the last campaign.")
    plans = [
        ("Active big baskets", heavier.iloc[0],
         "Start a small mail test here with a grocery or wine bundle."),
        ("Big baskets due back", heavier.iloc[1],
         "Try a small win-back mailer before committing phone time."),
        ("Active light shoppers", lighter.iloc[0],
         "Use low-cost web or in-store offers for everyday groceries."),
        ("Quiet light shoppers", lighter.iloc[1],
         "Save the mail and phone budget and use low-cost outreach."),
    ]
    for name, profile, plan in plans:
        print(f"\n{name} ({int(profile['customers']):,} customers)")
        print(f"  Typical customer: {profile['purchases']:g} purchases, "
              f"{profile[SPEND]:,.0f} in recorded spending, "
              f"and {profile[RECENCY]:g} days since the last purchase.")
        channels = ", ".join(
            f"{profile[column]:g} {label}" for label, column in CHANNELS.items()
        )
        print(f"  Median purchases by channel: {channels}. "
              f"Last campaign acceptance: {profile['response']:.1%}.")
        print(f"  {plan}")
    print("\nFor paid tests, keep a small randomly selected group uncontacted "
          "to measure how many extra purchases the outreach generates.")


def main():
    customers = load_customers()
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
