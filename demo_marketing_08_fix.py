"""Find the closest observed customer profiles on opposite sides of each question."""

from pathlib import Path

import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


CSV_PATH = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PURCHASE_CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
PROFILE = {
    "AGE": "Age (years)",
    "INCOME": "Recorded income",
    "KIDHOME": "Children at home",
    "TEENHOME": "Teenagers at home",
    "RECENCY": "Days since last purchase",
    "CUSTOMER_DAYS+": "Days as a customer",
    "NUMWEBVISITSMONTH+": "Website visits per month",
    "TOTAL_PURCHASES": "Recorded purchases",
}


def describe_closest(case, comparison, case_label, comparison_label):
    """Match each case to its closest comparison and report the closest pair."""
    print(f"Comparable records: {len(case):,} {case_label}; "
          f"{len(comparison):,} {comparison_label}.")
    if case.empty or comparison.empty:
        print("There are too few comparable records to find a pair.")
        return None

    fields = list(PROFILE)
    scaler = StandardScaler().fit(pd.concat([case[fields], comparison[fields]]))
    neighbors = NearestNeighbors(n_neighbors=1, metric="euclidean")
    neighbors.fit(scaler.transform(comparison[fields]))
    distances, matches = neighbors.kneighbors(scaler.transform(case[fields]))
    position = distances[:, 0].argmin()
    left = case.iloc[position]
    right = comparison.iloc[matches[position, 0]]

    print(f"Closest observed pair ({case_label} → {comparison_label}):")
    differences = [
        f"  {label}: {left[field]:,.0f} → {right[field]:,.0f}"
        for field, label in PROFILE.items()
        if left[field] != right[field]
    ]
    if differences:
        print("\n".join(differences))
        print(f"  Same values on {len(fields) - len(differences)} other profile measures.")
    else:
        print(f"  Same values on all {len(fields)} profile measures.")
    return left, right


def main():
    data = pd.read_csv(CSV_PATH, na_values="?")
    data["TOTAL_PURCHASES"] = data[PURCHASE_CHANNELS].sum(
        axis=1, min_count=len(PURCHASE_CHANNELS)
    )
    profiles = data.dropna(subset=list(PROFILE))

    print("Similarity is based on age, income, children and teens at home, days")
    print("since last purchase, customer tenure, website visits and purchase count.")
    print("The matching puts these measures on a common scale. The closest pair")
    print("is an observed example, so its differences alone cannot tell us what")
    print("would make a customer respond or pay full price.")
    print()

    print("1. Among customers who last bought over two months ago, who still responds?")
    lapsed = profiles.loc[profiles["RECENCY"] > 60]
    did_not_respond = lapsed.loc[lapsed["RESPONSE+"] == 0]
    responded = lapsed.loc[lapsed["RESPONSE+"] == 1]
    known_response = len(did_not_respond) + len(responded)
    if known_response:
        print(f"{len(responded):,} of {known_response:,} comparable customers "
              f"({len(responded) / known_response:.1%}) responded to the last campaign.")
    describe_closest(did_not_respond, responded, "who did not respond", "who responded")
    print()

    print("2. How close are customers who mostly buy on deals and at full price?")
    print("A majority means more than half of recorded web, catalog and store")
    print("purchases. Purchases without a recorded deal count as full price.")
    deals = profiles["NUMDEALSPURCHASES+"]
    totals = profiles["TOTAL_PURCHASES"]
    valid = totals.gt(0) & deals.ge(0) & deals.le(totals)
    mostly_deals = profiles.loc[valid & (2 * deals > totals)]
    mostly_full_price = profiles.loc[valid & (2 * deals < totals)]
    print(f"Skipped {int((~valid).sum()):,} records with no purchases or unusable "
          f"deal counts, and {int((valid & (2 * deals == totals)).sum()):,} even splits.")
    pair = describe_closest(mostly_deals, mostly_full_price,
                            "who mostly buy on deals", "who mostly pay full price")
    if pair is not None:
        for label, customer in zip(("Mostly deals", "Mostly full price"), pair):
            count = customer["NUMDEALSPURCHASES+"]
            total = customer["TOTAL_PURCHASES"]
            print(f"  {label}: {count:,.0f} of {total:,.0f} purchases on a deal "
                  f"({count / total:.0%}).")


if __name__ == "__main__":
    main()
