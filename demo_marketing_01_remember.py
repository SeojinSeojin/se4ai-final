"""Rank and segment customers for a limited outreach budget."""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def load_customers():
    data = pd.read_csv(Path(__file__).parent / "data/Marketing_Analytics.csv",
                       na_values="?")
    data.index = pd.RangeIndex(2, len(data) + 2, name="CSV line")
    return data


def main():
    data = load_customers()
    customers = pd.DataFrame({
        "tenure": data["CUSTOMER_DAYS+"],
        "purchases": data[["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
                           "NUMSTOREPURCHASES+"]].sum(axis=1, min_count=3),
        "recency": data["RECENCY"],
        "spend": data["MNTTOTAL"],
        "response": data["RESPONSE+"],
        "complaint": data["COMPLAIN-"],
    })

    eligible = customers.loc[customers["complaint"].eq(0)].dropna(
        subset=["tenure", "purchases"]
    ).copy()
    eligible["score"] = eligible[["tenure", "purchases"]].rank(pct=True).mean(axis=1)
    shortlist = eligible.sort_values(["score", "response", "recency"],
                                     ascending=[False, False, True]).head(10)

    print("Who should Sam contact first?")
    print(f"Start with these {len(shortlist)} customers out of {len(eligible):,} "
          "with no recorded complaint and known tenure and purchase counts.")
    print("Tenure and purchase count carry equal weight. Past offer response "
          "and a more recent purchase break ties.")
    print("Use the CSV line numbers to look up these records (header is line 1).")
    print(shortlist[["tenure", "purchases", "recency", "response"]].rename(columns={
        "tenure": "Days as customer", "purchases": "Purchases",
        "recency": "Days since last buy", "response": "Accepted last offer",
    }).replace({"Accepted last offer": {1: "Yes", 0: "No"}}).to_string())

    features = ["tenure", "purchases", "recency", "spend"]
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          KMeans(n_clusters=4, n_init=20, random_state=42))
    with threadpool_limits(limits=1):
        groups = model.fit_predict(customers[features])
    profiles = customers.groupby(groups).mean()

    # Name groups by their strongest practical distinguishing traits.
    high_value = profiles["spend"].idxmax()
    remaining = profiles.drop(high_value)
    lapsed = remaining["recency"].idxmax()
    remaining = remaining.drop(lapsed)
    established = remaining["tenure"].idxmax()
    light = remaining.drop(established).index[0]
    plans = [
        (high_value, "High spenders", "Try a premium wine or grocery offer."),
        (established, "Longer-standing shoppers", "Try a loyalty thank-you offer."),
        (light, "Newer active shoppers", "Try a low-cost offer to encourage a repeat shop."),
        (lapsed, "Longest since last shop", "Test a small win-back mailing before spending more."),
    ]

    print(f"\nFour customer types across {len(customers):,} records")
    print(f"Overall, {customers['response'].mean():.1%} accepted the last offer.")
    for group, name, plan in plans:
        profile = profiles.loc[group]
        count = (groups == group).sum()
        print(f"\n{name} ({count:,} customers, {count / len(customers):.0%})")
        print(f"  On average, {profile.tenure:,.0f} days as a customer, "
              f"{profile.purchases:.1f} purchases, {profile.recency:.0f} days "
              f"since last purchase, and {profile.spend:,.0f} in recorded spend.")
        print(f"  {profile.response:.1%} accepted the last offer. {plan}")


if __name__ == "__main__":
    main()
