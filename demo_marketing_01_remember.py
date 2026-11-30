"""Rank customers for outreach and describe four shopping segments."""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]


def show_shortlist(customers):
    measures = ["CUSTOMER_DAYS+", "purchases"]
    eligible = customers.loc[customers["COMPLAIN-"].eq(0)].dropna(subset=measures).copy()
    eligible["rank_score"] = eligible[measures].rank(pct=True).mean(axis=1)
    shortlist = eligible.sort_values(
        ["rank_score", "RESPONSE+", "RECENCY", "csv_line"],
        ascending=[False, False, True, True],
    ).head(10)

    print("1. Who are our best customers?")
    print("Start with these customers. Each has zero recorded complaints.")
    print("Time as a customer and number of purchases carry equal weight.")
    print("Purchases add up orders online, by catalog, and in store.")
    print("Ties favor a response to the last campaign, then a more recent purchase.")
    print("Use the CSV line number to find the record (the header is line 1).")
    print(shortlist[["csv_line", "CUSTOMER_DAYS+", "purchases", "RESPONSE+"]]
          .rename(columns={"csv_line": "CSV line", "CUSTOMER_DAYS+": "Customer days",
                           "purchases": "Purchases", "RESPONSE+": "Last response"})
          .replace({"Last response": {0: "No", 1: "Yes"}})
          .fillna("Unknown").to_string(index=False))


def show_segments(customers):
    features = ["RECENCY", "MNTTOTAL", "purchases"]
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        KMeans(n_clusters=4, random_state=42, n_init=10),
    )
    groups = customers.groupby(model.fit_predict(customers[features]))
    profiles = groups[features + ["RESPONSE+"]].mean()
    profiles["size"] = groups.size()
    by_spend = profiles.sort_values("MNTTOTAL", ascending=False)
    higher_spend = by_spend.iloc[:2].sort_values("RECENCY")
    lower_spend = by_spend.iloc[2:].sort_values("RECENCY")
    ordered = pd.concat([higher_spend, lower_spend])
    plans = [
        ("Active big spenders", "Give this group first call on the mail and phone budget."),
        ("Big spenders due back", "Test a small win-back mailing before expanding."),
        ("Active light shoppers", "Try a low-cost offer to encourage another purchase."),
        ("Lapsed light shoppers", "Put this group last for paid outreach."),
    ]

    print("\n2. Four customer types to plan for")
    print("Groups reflect days since last purchase, spending, and purchase frequency.")
    for (name, plan), (_, profile) in zip(plans, ordered.iterrows()):
        print(f"\n{name} ({profile['size']:,.0f} customers)")
        print(f"  On average: {profile['purchases']:.1f} purchases, "
              f"{profile['MNTTOTAL']:,.0f} in recorded spending, and "
              f"{profile['RECENCY']:.0f} days since the last purchase.")
        print(f"  {profile['RESPONSE+']:.0%} responded to the last campaign. {plan}")
    print("\nCampaign response rates describe past behavior. Customer days measure tenure.")


def load_customers(filename="Marketing_Analytics.csv"):
    path = Path(__file__).resolve().parent / "data" / filename
    customers = pd.read_csv(path, na_values="?")
    customers["csv_line"] = customers.index + 2
    return customers


def main():
    customers = load_customers()
    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    show_shortlist(customers)
    show_segments(customers)


if __name__ == "__main__":
    main()
