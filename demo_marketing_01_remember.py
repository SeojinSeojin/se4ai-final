"""Print a customer shortlist and four campaign planning segments."""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
WEB, CATALOG, STORE, DEALS = CHANNELS = [
    "NUMWEBPURCHASES+",
    "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+",
    "NUMDEALSPURCHASES+",
]
TENURE, COMPLAINT, RESPONSE = "CUSTOMER_DAYS+", "COMPLAIN-", "RESPONSE+"


def print_shortlist(customers):
    eligible = customers.loc[customers[COMPLAINT].eq(0)].dropna(
        subset=[TENURE, "Purchases"]
    )
    # Percentile ranks give tenure and purchase count equal weight.
    scores = eligible[[TENURE, "Purchases"]].rank(pct=True).mean(axis=1)
    shortlist = eligible.assign(score=scores).sort_values(
        ["score", RESPONSE, "RECENCY"], ascending=[False, False, True]
    ).head(10)

    print("Best customers for the first round of outreach")
    print(f"{len(eligible):,} qualify with zero recorded complaints and known tenure and purchase counts.")
    print("The top 10 balance time as a customer and number of purchases equally.")
    print("Past campaign response and more recent shopping break ties.")
    print("CSV line  Customer days  Purchases  Last offer response")
    for line, row in shortlist.iterrows():
        response = {0: "No", 1: "Yes"}.get(row[RESPONSE], "Unknown")
        print(f"{line:8}  {row[TENURE]:13,.0f}  {row['Purchases']:9.0f}  {response}")


def print_segments(customers):
    features = SimpleImputer(strategy="median").fit_transform(customers[CHANNELS])
    features = StandardScaler().fit_transform(features)
    with threadpool_limits(limits=1):
        labels = KMeans(n_clusters=4, n_init=20, random_state=42).fit_predict(features)

    grouped = customers.groupby(labels)
    profiles = grouped[CHANNELS + ["Purchases", RESPONSE]].mean()
    light = profiles["Purchases"].idxmin()
    deals = profiles.drop(index=light)[DEALS].idxmax()
    catalog = profiles.drop(index=[light, deals])[CATALOG].idxmax()
    web = profiles.drop(index=[light, deals, catalog]).index[0]

    print("\nFour customer types and how to reach them")
    print(f"Past offer response across all customers was {customers[RESPONSE].mean():.1%}.")
    for group, name, action in [
        (catalog, "Catalog regulars", "Test a small mailing featuring wine and grocery bundles."),
        (deals, "Deal seekers", "Test a targeted coupon with a minimum spend."),
        (web, "Web and store regulars", "Use online offers or in-store rewards to save mail budget."),
        (light, "Light shoppers", "Try a low-cost reactivation offer before spending on mail or calls."),
    ]:
        row = profiles.loc[group]
        count = grouped.size()[group]
        print(f"\n{name} ({count:,} customers, {count / len(customers):.0%})")
        print(f"  Average purchases per customer: {row[WEB]:.1f} web, "
              f"{row[CATALOG]:.1f} catalog, {row[STORE]:.1f} store. "
              f"Average deal purchases: {row[DEALS]:.1f}.")
        print(f"  Past offer response: {row[RESPONSE]:.1%}. {action}")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index = customers.index + 2  # CSV line numbers include the header.
    # Deal purchases can overlap with the three sales channels.
    customers["Purchases"] = customers[[WEB, CATALOG, STORE]].sum(axis=1, min_count=3)
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
