"""Print a customer shortlist and four shopping segments for Sam."""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_customers(filename="Marketing_Analytics.csv"):
    path = Path(__file__).with_name("data") / filename
    customers = pd.read_csv(path, na_values="?")
    customers.index += 2  # The header is line 1.
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    customers.columns = customers.columns.str.rstrip("+-")
    return customers


def main():
    customers = load_customers()

    channels = ["NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES"]
    customers["Purchases"] = customers[channels].sum(axis=1, min_count=len(channels))

    print("WHO ARE OUR BEST CUSTOMERS?")
    print("Start with these 10 customers with zero recorded complaints.")
    print("Purchase count and days as a customer carry equal weight in the ranking.")
    print("A yes on the recorded campaign breaks score ties, followed by recent shopping.")
    print("Purchase counts cover web, catalog and store. Deal purchases may overlap.")
    eligible = customers.loc[customers["COMPLAIN"].eq(0)].dropna(
        subset=["Purchases", "CUSTOMER_DAYS"]
    )
    score = eligible[["Purchases", "CUSTOMER_DAYS"]].rank(pct=True).mean(axis=1)
    shortlist = eligible.assign(score=score).sort_values(
        ["score", "RESPONSE", "RECENCY"], ascending=[False, False, True]
    ).head(10)
    columns = {
        "CUSTOMER_DAYS": "Days as customer",
        "RECENCY": "Days since purchase",
        "RESPONSE": "Campaign response",
    }
    display = shortlist[["Purchases", *columns]].rename(columns=columns).copy()
    display["Campaign response"] = display["Campaign response"].map({0: "No", 1: "Yes"})
    print(display.rename_axis("CSV line").to_string(na_rep="Unknown"))
    print("Use the CSV line number to locate each record.")

    print("\nFOUR CUSTOMER TYPES AND HOW TO REACH THEM")
    features = ["Purchases", "MNTTOTAL", "RECENCY", "CUSTOMER_DAYS"]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=4, random_state=42, n_init=10),
    )
    groups = customers.groupby(model.fit_predict(customers[features]))
    profile = groups[features + ["RESPONSE"]].mean().sort_values("MNTTOTAL")
    plans = [
        ("Recent light shoppers", "Try a low-cost reminder with an everyday grocery offer."),
        ("Lapsed light shoppers", "Test a small win-back mailing and reserve calls for other groups."),
        ("High-value regulars", "Send a tailored grocery or wine offer."),
        ("Longtime top spenders", "Prioritize personal outreach for a premium wine or loyalty offer."),
    ]
    for (group, row), (name, plan) in zip(profile.iterrows(), plans):
        size = groups.size().loc[group]
        print(f"\n{name} ({size:,} customers, {size / len(customers):.0%})")
        print(f"Average {row['Purchases']:.1f} purchases, {row['MNTTOTAL']:.0f} total spend, "
              f"{row['RECENCY']:.0f} days since purchase, "
              f"{row['CUSTOMER_DAYS']:.0f} days as a customer.")
        print(f"Recorded campaign response was {row['RESPONSE']:.0%}. {plan}")


if __name__ == "__main__":
    main()
