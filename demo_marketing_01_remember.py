"""Rank outreach prospects and profile shopping groups in the MOOT export."""

from math import log1p
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHORTLIST_SIZE = 20
GROUP_COUNT = 5
CHANNELS = ["NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES"]
PRODUCTS = [
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
]


def load_customers():
    customers = pd.read_csv(DATA, na_values="?", dtype=str)
    # Read MOOT types before removing the objective suffixes.
    for name in customers.columns:
        if not name.endswith("X") and name[0].isupper():
            customers[name] = pd.to_numeric(customers[name])
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    customers = customers.rename(columns=lambda name: name.rstrip("+-"))
    customers.index = pd.RangeIndex(2, len(customers) + 2, name="CSV line")

    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    customers["spend"] = customers[PRODUCTS].sum(axis=1, min_count=len(PRODUCTS))
    customers["wine share"] = customers["MNTWINES"] / customers["spend"].where(
        customers["spend"] > 0
    )
    for channel, column in zip(("web", "catalog", "store"), CHANNELS):
        customers[f"{channel} share"] = customers[column] / customers["purchases"].where(
            customers["purchases"] > 0
        )
    return customers


def print_shortlist(customers):
    candidates = customers.loc[customers["COMPLAIN"].eq(0)].dropna(
        subset=["purchases", "CUSTOMER_DAYS"]
    ).copy()
    candidates["score"] = candidates[["purchases", "CUSTOMER_DAYS"]].rank(pct=True).mean(axis=1)
    shortlist = candidates.sort_values(
        ["score", "RECENCY", "spend"],
        ascending=[False, True, False],
        kind="stable",
    ).head(SHORTLIST_SIZE)

    print("1. Who are our best customers?")
    print(
        f"Start with these {len(shortlist)} records out of {len(candidates):,} with "
        "zero recorded complaints and known purchase counts and tenure."
    )
    print(
        "The ranking gives equal weight to purchase count and time as a customer. "
        "A more recent purchase, then higher spending, breaks ties."
    )
    print(
        "The export has no customer IDs or contact details. CSV line 2 is the first "
        "customer record. Match lines back to your customer system before outreach."
    )
    print("Identical rows are kept because they may belong to different customers.")
    display = shortlist.rename(columns={
        "purchases": "Purchases",
        "CUSTOMER_DAYS": "Member days",
        "RECENCY": "Days since purchase",
        "RESPONSE": "Last offer",
    })[["Purchases", "Member days", "Days since purchase", "Last offer"]]
    display["Last offer"] = display["Last offer"].map({
        1: "Accepted", 0: "No acceptance",
    }).fillna("Unknown")
    print(display.to_string(na_rep="Unknown"))


def print_groups(customers):
    features = [
        "spend", "wine share", "NUMDEALSPURCHASES", "web share", "catalog share",
    ]
    # A log transformation limits the influence of the highest spenders.
    shopping = customers[features].copy()
    shopping["spend"] = shopping["spend"].map(log1p, na_action="ignore")
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=GROUP_COUNT, n_init=20, random_state=42),
    )
    groups = customers.groupby(model.fit_predict(shopping))
    profiles = groups.mean(numeric_only=True).sort_values("spend", ascending=False)
    counts = groups.size()

    # Name the groups by their distinguishing averages, independent of K-means labels.
    top_spenders = profiles["spend"].idxmax()
    low_spenders = profiles["spend"].idxmin()
    middle = profiles.drop(index=[top_spenders, low_spenders])
    deal_shoppers = middle["NUMDEALSPURCHASES"].idxmax()
    others = middle.drop(index=deal_shoppers)
    wine_shoppers = others["wine share"].idxmax()
    grocery_shoppers = others.drop(index=wine_shoppers).index[0]
    plans = {
        top_spenders: ("Big-basket regulars", "Test a premium grocery-and-wine mailer."),
        low_spenders: ("Occasional store shoppers", "Use in-store offers and save the phone budget."),
        deal_shoppers: ("Deal seekers", "Test a targeted coupon or value bundle."),
        wine_shoppers: ("Wine enthusiasts", "Test a curated wine offer with online ordering."),
        grocery_shoppers: ("Light grocery shoppers", "Try a small grocery bundle at checkout."),
    }

    print("\n2. What kinds of customers do we have?")
    print(
        "Five groups based on spending, wine share, deal purchases, and shopping channels. "
        f"Across all {len(customers):,} records, "
        f"{customers['RESPONSE'].mean():.0%} accepted the last offer."
    )
    for label, profile in profiles.iterrows():
        name, offer = plans[label]
        print(f"\n{name} ({counts[label]:,} records, {counts[label] / len(customers):.0%})")
        print(
            f"  Averages per record: {profile['purchases']:.1f} purchases, "
            f"{profile['spend']:,.0f} total spend, {profile['wine share']:.0%} of spend on wine, "
            f"and {profile['NUMDEALSPURCHASES']:.1f} purchases on a deal."
        )
        print(
            f"  Purchase mix: {profile['store share']:.0%} store, {profile['web share']:.0%} web, "
            f"{profile['catalog share']:.0%} catalog. Last offer acceptance: {profile['RESPONSE']:.0%}."
        )
        print(f"  {offer}")
    print("\nOffer acceptance describes past behavior. Tenure is used as a sign of loyalty.")


def main():
    customers = load_customers()
    print_shortlist(customers)
    print_groups(customers)


if __name__ == "__main__":
    main()
