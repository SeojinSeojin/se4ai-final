"""Summarize customer priorities and shopping segments for the retailer."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
SHORTLIST_SIZE = 10


def load_customers():
    data = pd.read_csv(DATA, na_values="?")
    data = data.loc[:, ~data.columns.str.endswith("X")].copy()
    for column in data:
        if column[0].isupper():
            data[column] = pd.to_numeric(data[column], errors="raise")
    data.index = pd.RangeIndex(1, len(data) + 1, name="record")
    data["purchases"] = data[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    return data


def print_shortlist(data):
    eligible = data.loc[data["COMPLAIN-"].eq(0)].dropna(
        subset=["CUSTOMER_DAYS+", "purchases"]
    ).copy()
    loyalty = eligible["CUSTOMER_DAYS+"].rank(pct=True)
    frequency = eligible["purchases"].rank(pct=True)
    eligible["priority"] = (loyalty + frequency) / 2
    top = eligible.sort_values(
        ["priority", "RECENCY", "RESPONSE+"], ascending=[False, True, False]
    ).head(SHORTLIST_SIZE)

    print("1. Who are our best customers?")
    print(f"Start with these {len(top)} of {len(eligible):,} customers with no recorded "
          "complaints and known tenure and purchase counts.")
    print("We give tenure and purchase count equal weight by comparing each with "
          "other eligible customers. Ties favor more recent buyers, then past responders.")
    print("Purchases cover web, catalog and store. Deal purchases are left out "
          "of the sum because they can overlap those channels.")
    print("Record numbers count data rows from 1, excluding the header. "
          "The CSV has no customer IDs or contact details. Verify identities and "
          "check repeated profiles against your contact list before outreach.")
    table = top[["CUSTOMER_DAYS+", "purchases", "RECENCY", "RESPONSE+"]].copy()
    table.columns = ["Days as customer", "Purchases", "Days since purchase", "Past campaign response"]
    table["Past campaign response"] = table["Past campaign response"].map(
        {0: "No", 1: "Yes"}
    ).fillna("Unknown")
    print(table.reset_index().rename(columns={"record": "CSV record"}).to_string(
        index=False, na_rep="Unknown"
    ))
    print()


def segment_customers(data):
    # Log transforms reduce the influence of very large spending and purchase totals.
    features = pd.DataFrame({
        "spending": np.log1p(data["MNTTOTAL"]),
        "purchases": np.log1p(data["purchases"]),
        "wine share": data["MNTWINES"] / data["MNTTOTAL"].where(data["MNTTOTAL"].gt(0)),
        "web share": data[CHANNELS[0]] / data["purchases"].where(data["purchases"].gt(0)),
        "recency": data["RECENCY"],
    })
    filled = SimpleImputer(strategy="median").fit_transform(features)
    scaled = StandardScaler().fit_transform(filled)
    return KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(scaled)


def print_segments(data):
    groups = data.assign(segment=segment_customers(data)).groupby("segment")
    ordered = groups["MNTTOTAL"].median().sort_values().index
    print("2. What customer types can we plan for?")
    print("Four groups based on recorded spending, purchase count, wine share of "
          "spend, web share of purchases and how recently they bought.")
    print("Missing values in the grouping inputs use the typical value across customers.")
    # These names describe the fitted groups in ascending order of median spend.
    plans = [
        ("Occasional wine shoppers", "Try a single wine special in a low-cost mailing."),
        ("Occasional grocery shoppers", "Test a grocery coupon in a small mailing."),
        ("Frequent wine shoppers", "Test a curated wine selection by mail."),
        ("High-spend regulars", "Test a personal call about a grocery and wine offer."),
    ]
    for label, (name, plan) in zip(ordered, plans):
        group = groups.get_group(label)
        median = group.median(numeric_only=True)
        wine = (group["MNTWINES"] / group["MNTTOTAL"].where(group["MNTTOTAL"].gt(0))).median()
        web = (group[CHANNELS[0]] / group["purchases"].where(group["purchases"].gt(0))).median()
        response = group["RESPONSE+"].mean()
        print(f"\n{name} — {len(group):,} customers ({len(group) / len(data):.0%})")
        print(f"  Typical recorded spend {median['MNTTOTAL']:,.0f}, "
              f"{median['purchases']:.0f} purchases, "
              f"{median['RECENCY']:.0f} days since last purchase.")
        print(f"  Typical wine share {wine:.0%}, web purchase share {web:.0%}. "
              f"Past campaign response {response:.1%}.")
        print(f"  {plan}")
    print("\nPast response rates describe the recorded campaign. Test offers on "
          "small samples before committing the mail and phone budget.")


def main():
    data = load_customers()
    print(f"Customer marketing summary for Sam — {len(data):,} records\n")
    print_shortlist(data)
    print_segments(data)


if __name__ == "__main__":
    main()
