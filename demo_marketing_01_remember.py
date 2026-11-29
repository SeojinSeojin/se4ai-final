"""Customer shortlist and shopping segments for the marketing team."""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = {
    "NUMWEBPURCHASES+": "online",
    "NUMCATALOGPURCHASES+": "catalog",
    "NUMSTOREPURCHASES+": "in store",
}


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for column in customers:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column])
    # Deal purchases can overlap channel purchases, so leave them out of the sum.
    customers["purchases"] = customers[list(CHANNELS)].sum(axis=1, skipna=False)
    customers["csv_row"] = customers.index + 2
    return customers


def print_shortlist(customers):
    eligible = customers.loc[customers["COMPLAIN-"].eq(0)].dropna(
        subset=["CUSTOMER_DAYS+", "purchases", "RECENCY"]
    ).copy()
    loyalty_and_frequency = eligible[["CUSTOMER_DAYS+", "purchases"]]
    eligible["priority"] = loyalty_and_frequency.rank(pct=True).mean(axis=1)
    shortlist = eligible.sort_values(
        ["priority", "RESPONSE+", "RECENCY", "csv_row"],
        ascending=[False, False, True, True],
    ).head(10)

    print("1. Who should get the first outreach?")
    print(
        f"{len(eligible):,} of {len(customers):,} customers have zero recorded "
        "complaints and enough purchase history to rank."
    )
    print(
        "The shortlist gives equal weight to time as a customer and number of "
        "purchases. Ties favor past campaign responders, then more recent shoppers."
    )
    print("Customer IDs are absent. The CSV row numbers count the header as row 1.")
    display = shortlist.rename(columns={
        "csv_row": "CSV row",
        "CUSTOMER_DAYS+": "Days as customer",
        "purchases": "Purchases",
        "RECENCY": "Days since purchase",
        "RESPONSE+": "Last campaign response",
    }).copy()
    display["Last campaign response"] = (
        display["Last campaign response"].map({0: "No", 1: "Yes"}).fillna("Unknown")
    )
    print(display[[
        "CSV row", "Days as customer", "Purchases", "Days since purchase",
        "Last campaign response",
    ]].to_string(index=False))
    print("Past purchases and responses guide outreach. Future response and retention are unknown.")


def print_segments(customers):
    features = [*CHANNELS, "MNTTOTAL"]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=4, n_init=20, random_state=42),
    )
    groups = customers.assign(segment=model.fit_predict(customers[features]))
    segments = sorted(groups.groupby("segment"), key=lambda group: group[1]["MNTTOTAL"].mean())

    print("\n2. What customer types should we plan for?")
    print(
        "Four groups based on spending and purchase counts by channel. "
        f"Overall, {customers['RESPONSE+'].mean():.0%} responded to the last campaign."
    )
    names_and_plans = [
        ("Occasional shoppers", "Use low-cost offers and reserve paid contact for a small test."),
        ("Online and store regulars", "Use digital offers tied to their next store visit."),
        ("Frequent store shoppers", "Try in-store rewards and promote the next visit."),
        ("High-spending catalog shoppers", "Test premium grocery and wine offers by mail."),
    ]
    for (_, members), (name, plan) in zip(segments, names_and_plans):
        channel_counts = ", ".join(
            f"{members[column].mean():.1f} {label}" for column, label in CHANNELS.items()
        )
        print(f"\n{name} | {len(members):,} customers ({len(members) / len(customers):.0%})")
        print(
            f"  Average recorded spend {members['MNTTOTAL'].mean():,.0f}. "
            f"Average purchases {channel_counts}."
        )
        print(f"  Last campaign response {members['RESPONSE+'].mean():.0%}. {plan}")


if __name__ == "__main__":
    customers = load_customers()
    print_shortlist(customers)
    print_segments(customers)
