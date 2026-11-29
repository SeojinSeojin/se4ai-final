"""Describe loyal customers and actionable shopping segments from the MOOT CSV."""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ["NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES"]


def load_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values="?")
    customers.index = pd.RangeIndex(1, len(customers) + 1, name="record")
    for name in customers.columns:
        if name.endswith("X"):
            customers = customers.drop(columns=name)
        elif name[0].isupper():
            customers[name] = pd.to_numeric(customers[name])
    return customers.rename(columns=lambda name: name.removesuffix("+").removesuffix("-"))


def response_rate(customers):
    rate = customers["RESPONSE"].mean()
    return f"{rate:.1%}" if pd.notna(rate) else "unknown"


def print_best_customers(customers):
    eligible = customers.loc[customers["COMPLAIN"].eq(0)].dropna(
        subset=["CUSTOMER_DAYS", "purchases"]
    )
    print("1. Who are our best customers?")
    if eligible.empty:
        print("No records have both a confirmed zero complaint flag and complete buying and tenure data.")
        return
    ranking = eligible[["CUSTOMER_DAYS", "purchases"]].rank(pct=True).mean(axis=1)
    cutoff = ranking.quantile(0.90)
    shortlist = eligible.assign(rank=ranking).loc[ranking.ge(cutoff)].sort_values(
        "rank", ascending=False, kind="stable"
    )
    print(
        f"Start with {len(shortlist):,} customers in the top tenth of the eligible group "
        "(including ties). They have no recorded complaint and rank highest on a blend "
        "of time as a customer and recorded purchase count, weighted equally."
    )
    print(
        f"Typical shortlist customer: {shortlist['purchases'].median():g} purchases "
        f"and {shortlist['CUSTOMER_DAYS'].median():,.0f} days as a customer (medians). "
        f"Past campaign response: {response_rate(shortlist)} on the shortlist, "
        f"{response_rate(customers)} across the file."
    )
    print("First 10 records in priority order (record 1 is the first data row):")
    for record, row in shortlist.head(10).iterrows():
        print(f"  Record {record:>4}: {row['purchases']:2.0f} purchases, "
              f"{row['CUSTOMER_DAYS']:,.0f} days as a customer")
    print("Full shortlist in priority order:")
    for start in range(0, len(shortlist), 20):
        print("  " + ", ".join(map(str, shortlist.index[start:start + 20])))
    print("The export has no customer IDs. Match records to the customer list before contacting anyone.")


def print_segments(customers):
    features = customers[CHANNELS + ["RECENCY"]]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=4, n_init=20, random_state=42),
    )
    with threadpool_limits(limits=1):
        labels = model.fit_predict(features)

    print("\n2. What customer types can we plan for?")
    print("Four groups based on store, web and catalog purchases and days since the last purchase.")
    plans = {
        (True, True): ("Active regulars", "Give these customers first pick of mail or phone offers."),
        (True, False): ("Lapsed regulars", "Test a small win-back mailing before spending on calls."),
        (False, True): ("Active light shoppers", "Try an in-store offer to encourage a repeat visit."),
        (False, False): ("Lapsed light shoppers", "Give this group the lowest priority for paid outreach."),
    }
    for _, group in customers.assign(segment=labels).groupby("segment"):
        typical = group[CHANNELS + ["RECENCY"]].median()
        profile = (
            group["purchases"].median() > customers["purchases"].median(),
            typical["RECENCY"] <= customers["RECENCY"].median(),
        )
        name, plan = plans[profile]
        print(f"  {name} ({len(group):,} customers) | typical purchases: "
              f"{typical['NUMSTOREPURCHASES']:g} store, {typical['NUMWEBPURCHASES']:g} web, "
              f"{typical['NUMCATALOGPURCHASES']:g} catalog | "
              f"{typical['RECENCY']:g} days since purchase | "
              f"{response_rate(group)} past response")
        print(f"    {plan}")


def main():
    customers = load_customers()
    # Deal purchases can overlap channel totals. Web visits are not purchases.
    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    print_best_customers(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
