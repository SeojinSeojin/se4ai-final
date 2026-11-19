"""Print a customer shortlist and shopping segments for Sam."""
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
OTHER_PRODUCTS = [
    "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
]
SEGMENT_PLANS = {
    (False, True): ("Active light shoppers", "Try a low-cost grocery offer."),
    (False, False): ("Lapsed light shoppers", "Save phone calls for higher priorities."),
    (True, True): ("Active big spenders", "Give this group first pick of wine offers."),
    (True, False): ("Lapsed big spenders", "Test a wine win-back offer on a small sample."),
}


def show_shortlist(customers):
    eligible = customers.loc[customers["COMPLAIN-"].eq(0)].dropna(
        subset=["tenure", "purchases", "days since purchase"]
    ).copy()
    eligible["priority"] = (
        eligible["tenure"].rank(pct=True)
        + eligible["purchases"].rank(pct=True)
        + eligible["days since purchase"].rank(pct=True, ascending=False)
    ) / 3
    leaders = eligible.sort_values(
        ["priority", "RESPONSE+", "tenure"], ascending=False
    ).head(10)

    print("1. Who should Sam contact first?")
    print("Start with these 10 customers. All have zero recorded complaints.")
    print("The ranking gives equal weight to longer tenure, more purchases and")
    print("more recent shopping. A recorded campaign response breaks score ties.")
    print("Use the CSV line number to look up each record (header is line 1).")
    print(f"{'CSV line':>8} {'Years with us':>14} {'Purchases':>10}"
          f" {'Days since purchase':>20}  {'Campaign response'}")
    for line, row in leaders.iterrows():
        response = {0: "No", 1: "Yes"}.get(row["RESPONSE+"], "Unknown")
        print(f"{line:>8} {row['tenure'] / 365.25:>14.1f} {row['purchases']:>10.0f}"
              f" {row['days since purchase']:>20.0f}  {response}")


def show_segments(customers):
    features = ["purchases", "days since purchase", "wine spend", "other spend"]
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        KMeans(n_clusters=4, random_state=42, n_init=20),
    )
    segments = customers.assign(segment=model.fit_predict(customers[features]))
    groups = sorted(
        (group for _, group in segments.groupby("segment")),
        key=lambda group: group["wine spend"].mean() + group["other spend"].mean(),
    )
    print("\n2. What customer types can Sam plan for?")
    print("Four groups based on purchase counts, shopping recency, and wine and")
    print("other spending. Campaign response is shown as context for planning.")
    typical = customers[features].mean()
    for group in groups:
        avg = group[features].mean()
        response = group["RESPONSE+"].mean()
        big_spenders = avg["wine spend"] + avg["other spend"] > (
            typical["wine spend"] + typical["other spend"]
        )
        active = avg["days since purchase"] < typical["days since purchase"]
        name, plan = SEGMENT_PLANS[big_spenders, active]
        print(f"\n  {name} — {len(group):,} customers ({len(group) / len(customers):.0%})")
        print(f"  Average {avg['purchases']:.1f} purchases, last purchase "
              f"{avg['days since purchase']:.0f} days ago")
        print(f"  Average spend {avg['wine spend']:.0f} on wine and "
              f"{avg['other spend']:.0f} on other products")
        print(f"  Recorded campaign response rate {response:.0%}")
        print(f"  {plan}")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2
    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    customers["tenure"] = customers["CUSTOMER_DAYS+"]
    customers["days since purchase"] = customers["RECENCY"]
    customers["wine spend"] = customers["MNTWINES"]
    customers["other spend"] = customers[OTHER_PRODUCTS].sum(
        axis=1, min_count=len(OTHER_PRODUCTS)
    )
    show_shortlist(customers)
    show_segments(customers)


if __name__ == "__main__":
    main()
