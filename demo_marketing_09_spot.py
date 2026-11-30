"""Review suspect entries and compare spending among similar households."""

import numpy as np
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import load_customers

FAMILY = ["KIDHOME", "TEENHOME"]
TOTAL = "MNTTOTAL"
REGULAR = "MNTREGULARPRODS"


def review_records(customers):
    print("1. Which records should Sam check for possible data errors?")
    print("Use the CSV line numbers below to find the records. The header is line 1.")
    print("For this review, flag income below 5,000 or above 100,000. "
          "These are review thresholds, and either value could be genuine.")
    income = customers["INCOME"]
    odd_income = income.lt(5_000) | income.gt(100_000)
    spending = [name for name in customers if name.startswith("MNT") and not name.endswith("X")]
    negative = customers[spending].lt(0)
    flagged = odd_income | negative.any(axis=1)
    print(f"{flagged.sum()} records to review, including {odd_income.sum()} with unusual "
          f"income and {negative.any(axis=1).sum()} with a negative spending entry.")
    for index, row in customers.loc[flagged].iterrows():
        reasons = [f"unusual income {row['INCOME']:,.0f}"] if odd_income[index] else []
        reasons.extend(f"negative {field} ({row[field]:,.0f})"
                       for field in spending if negative.at[index, field])
        print(f"  Line {row['csv_line']:.0f} — " + ", ".join(reasons))
    regular_negative = negative[REGULAR]
    if regular_negative.any():
        rows = customers.loc[regular_negative]
        if rows[REGULAR].eq(rows[TOTAL] - rows["MNTGOLDPRODS"]).all():
            print("The negative regular-product amounts match total spending minus gold-product "
                  "spending. Check how that field is calculated before correcting any entries.")
    return customers.loc[~flagged]


def compare_spending(customers):
    print("\n2. Who spent much more or less than similar customers?")
    print("Each comparison uses up to 20 other customers with the same numbers of children "
          "and teens at home and the closest recorded incomes. Typical spending is their median.")
    print("Spending uses the file's recorded total, which excludes gold products. "
          "Records flagged above, records missing comparison details, and households "
          "with fewer than five eligible peers are skipped.")
    eligible = customers.dropna(subset=["INCOME", *FAMILY, TOTAL]).copy()
    eligible["typical"] = np.nan
    for _, group in eligible.groupby(FAMILY):
        count = min(20, len(group) - 1)
        if count < 5:
            continue
        # Querying without an input array leaves each customer out of their own peer group.
        peers = NearestNeighbors(n_neighbors=count).fit(group[["INCOME"]])
        positions = peers.kneighbors(return_distance=False)
        eligible.loc[group.index, "typical"] = np.median(group[TOTAL].to_numpy()[positions], axis=1)

    compared = eligible.dropna(subset=["typical"]).copy()
    compared["gap"] = compared[TOTAL] - compared["typical"]
    print(f"Compared {len(compared):,} customers. Here are the five largest gaps in each direction.")
    for label, ranked in [("Spent more", compared.nlargest(5, "gap")),
                          ("Spent less", compared.nsmallest(5, "gap"))]:
        print(label)
        direction = 1 if label == "Spent more" else -1
        for _, row in ranked.loc[ranked["gap"].mul(direction).gt(0)].iterrows():
            print(f"  Line {row['csv_line']:.0f} — spent {row[TOTAL]:,.0f} vs. "
                  f"{row['typical']:,.1f} typical ({row['gap']:+,.1f}), "
                  f"income {row['INCOME']:,.0f}, child count {row['KIDHOME']:.0f}, and "
                  f"teen count {row['TEENHOME']:.0f}.")


def main():
    compare_spending(review_records(load_customers()))


if __name__ == "__main__":
    main()
