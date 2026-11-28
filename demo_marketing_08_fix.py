"""Compare customers with their closest observed counterparts."""

from pathlib import Path

import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler


CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
FEATURES = {
    "AGE": "age (years)",
    "INCOME": "recorded income",
    "KIDHOME": "children at home",
    "TEENHOME": "teens at home",
    "CUSTOMER_DAYS+": "time as a customer (days)",
    "RECENCY": "days since last purchase",
    "PURCHASES": "total purchases",
    "NUMWEBVISITSMONTH+": "website visits per month",
    "MNTWINES": "recorded wine spend",
}


def compare(question, source, reference, source_name, reference_name):
    """Find one nearest observed reference per customer, allowing reuse."""
    print(f"\n{question}")
    columns = list(FEATURES)
    source_profiles = source[columns].dropna()
    reference_profiles = reference[columns].dropna()
    if source_profiles.empty or reference_profiles.empty:
        print("There are too few complete customer records for this comparison.")
        return

    # Scale by the reference group's middle-half spread so income and days
    # don't dominate just because they're measured in larger units.
    scaler = RobustScaler().fit(reference_profiles)
    search = NearestNeighbors(n_neighbors=1).fit(scaler.transform(reference_profiles))
    distances, indices = search.kneighbors(scaler.transform(source_profiles))
    matched = reference_profiles.iloc[indices.ravel()].set_axis(source_profiles.index)
    print(
        f"Compared {len(source_profiles):,} {source_name} with "
        f"{len(reference_profiles):,} eligible {reference_name}. "
        f"The closest matches used {len(set(indices.ravel())):,} distinct customers."
    )
    skipped = len(source) + len(reference) - len(source_profiles) - len(reference_profiles)
    if skipped:
        print(f"Skipped {skipped:,} profiles with missing comparison fields.")

    closest = distances.ravel().argmin()
    before = source_profiles.iloc[closest]
    after = matched.iloc[closest]
    changes = [
        f"{label} ({before[field]:,.0f} vs. {after[field]:,.0f})"
        for field, label in FEATURES.items()
        if before[field] != after[field]
    ]
    if changes:
        print("Closest observed pair, in the group order above. "
              "Differences were " + ", ".join(changes) + ".")
    else:
        print("The closest observed pair had identical values on all comparison fields.")

    print("Across all matched pairs, the median differences in shopping habits were:")
    gaps = (matched - source_profiles).median()
    for field in ("PURCHASES", "NUMWEBVISITSMONTH+", "MNTWINES"):
        gap = gaps[field]
        description = f"{abs(gap):,.1f} {'higher' if gap > 0 else 'lower'}" if gap else "zero"
        print(f"  {FEATURES[field].capitalize()}: {description} for {reference_name}.")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for column in customers.columns:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column])

    customers["PURCHASES"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    inactive = customers.loc[customers["RECENCY"] > 60]
    print(
        "Matches use age, income, household size by child and teen counts, "
        "tenure, days since purchase, purchase volume, website visits, and wine spend."
    )
    compare(
        "What differs between inactive customers who did and didn't respond?",
        inactive.loc[inactive["RESPONSE+"] == 0],
        inactive.loc[inactive["RESPONSE+"] == 1],
        "nonresponders inactive for over 60 days",
        "responders inactive for over 60 days",
    )

    # Treat deal purchases as a subset of web, catalog, and store purchases.
    deals = customers["NUMDEALSPURCHASES+"]
    total = customers["PURCHASES"]
    eligible = (total > 0) & deals.between(0, total)
    mostly_deals = eligible & (2 * deals > total)
    mostly_full_price = eligible & (2 * deals < total)
    compare(
        "What differs between customers who mostly buy on deals and those who mostly pay full price?",
        customers.loc[mostly_deals],
        customers.loc[mostly_full_price],
        "mostly-deal shoppers",
        "mostly-full-price shoppers",
    )
    print(
        f"Full price is estimated from purchases without a recorded deal. "
        f"Excluded {(eligible & (2 * deals == total)).sum():,} evenly split shoppers "
        f"and {(~eligible).sum():,} records without usable purchase counts."
    )
    print("\nThese are historical comparisons. A difference alone can't tell us what will change customer behavior.")


if __name__ == "__main__":
    main()
