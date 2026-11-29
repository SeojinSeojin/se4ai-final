"""Flag possible data errors and unusually high or low spending among peers."""

import pandas as pd
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import DATA
from demo_marketing_05_blame import PROFILE


INCOME = "INCOME"
FAMILY = ["KIDHOME", "TEENHOME"]
SPEND = "MNTTOTAL"
PEERS = 20
SHOW = 5


def check_records(customers):
    spending = [name for name in customers if name.startswith("MNT")
                and not name.endswith("X")]
    negative = customers[spending].lt(0)
    income = customers[INCOME]
    lower, upper = income.quantile([0.25, 0.75])
    margin = 1.5 * (upper - lower)
    unusual_income = income.notna() & (
        income.le(0) | income.lt(lower - margin) | income.gt(upper + margin)
    )
    flagged = negative.any(axis=1) | unusual_income

    print("1. Customer records to verify")
    print(f"{flagged.sum():,} of {len(customers):,} records flagged. "
          f"{unusual_income.sum():,} had unusually low or high income "
          f"using a cutoff based on the middle half of recorded incomes "
          f"(upper cutoff {upper + margin:,.0f}, and income must be positive). "
          f"{income.isna().sum():,} had missing income.")
    print(f"{negative.any(axis=1).sum():,} records had negative spending entries.")
    for line, row in customers.loc[flagged].iterrows():
        if unusual_income.at[line]:
            print(f"  Line {line} | unusual income {row[INCOME]:,.0f}")
        for field in negative.columns[negative.loc[line]]:
            label = "regular-product spending" if field == "MNTREGULARPRODS" else field
            print(f"  Line {line} | {label} {row[field]:,.0f}")
    if negative.get("MNTREGULARPRODS", pd.Series(dtype=bool)).any():
        print("Check how regular-product spending was calculated against the source records.")
    return customers.loc[~flagged]


def compare_spending(customers):
    eligible = customers.dropna(subset=[INCOME, *FAMILY, SPEND])
    comparisons = []
    for _, group in eligible.groupby(FAMILY):
        if len(group) < 2:
            continue
        neighbors = NearestNeighbors(n_neighbors=min(PEERS, len(group) - 1))
        neighbors.fit(group[[INCOME]])
        # A query without an input array excludes each customer from their own peers.
        positions = neighbors.kneighbors(return_distance=False)
        peer_spend = group[SPEND].to_numpy()[positions]
        typical = pd.DataFrame(peer_spend, index=group.index).median(axis=1)
        comparisons.append(group.assign(typical=typical, gap=group[SPEND] - typical))

    print("\n2. Who spends far more or far less than similar customers?")
    print(f"We use recorded spending on food and drink (excluding gold products). "
          f"We compare each customer's spending with the median for up to {PEERS} "
          "other customers with the same counts of young children and teenagers "
          "at home and the closest incomes. Flagged and incomplete records are excluded.")
    if not comparisons:
        print("There are too few complete records with matching families.")
        return

    ranked = pd.concat(comparisons)
    print(f"Compared {len(ranked):,} customers. Here are the largest spending gaps.")
    for heading, results in [
        ("Spending more", ranked.loc[ranked.gap.gt(0)].nlargest(SHOW, "gap")),
        ("Spending less", ranked.loc[ranked.gap.lt(0)].nsmallest(SHOW, "gap")),
    ]:
        print(f"\n{heading}")
        if results.empty:
            print("  No customers in this group.")
        for line, row in results.iterrows():
            family = ", ".join(f"{PROFILE[field].lower()} {row[field]:.0f}"
                               for field in FAMILY)
            print(f"  Line {line} | income {row[INCOME]:,.0f} | {family} | "
                  f"spent {row[SPEND]:,.0f} | typical peer {row.typical:,.0f} | "
                  f"gap {row.gap:+,.0f}")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2
    print("Customer records are identified by CSV line number, with the header on line 1.\n")
    compare_spending(check_records(customers))


if __name__ == "__main__":
    main()
