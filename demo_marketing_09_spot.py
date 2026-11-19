"""Flag questionable records and compare spending with similar households."""

import pandas as pd
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import DATA, SPEND

INCOME = "INCOME"
FAMILY = ["KIDHOME", "TEENHOME"]
PEERS = 20


def review_records(customers):
    spending = customers.filter(regex=r"^MNT.*(?<!X)$")
    income = customers[INCOME]
    unusual_income = income.lt(5_000) | income.gt(100_000)
    negative_spending = spending.lt(0)
    flagged = unusual_income | negative_spending.any(axis=1)

    print("Which records should Sam check for possible data errors?")
    print("  Review incomes below 5,000 or above 100,000 and any negative spending.")
    print(f"  {flagged.sum():,} records to check. CSV line numbers count the header as line 1.")
    for line in customers.index[flagged]:
        reasons = []
        if unusual_income.at[line]:
            reasons.append(f"unusual income of {income.at[line]:,.0f}")
        for column in spending.columns[negative_spending.loc[line]]:
            label = {"MNTREGULARPRODS": "regular-product spending",
                     SPEND: "total spending"}.get(column, column)
            reasons.append(f"{label} is {spending.at[line, column]:,.0f}")
        print(f"  Line {line:,} — " + ", ".join(reasons))
    print("  Check the source records before correcting any values. "
          "Regular-product spending is a derived field, so check its calculation too.")
    return customers.loc[~flagged]


def compare_spending(customers):
    comparisons = []
    for _, family in customers.groupby(FAMILY):
        count = min(PEERS, len(family) - 1)
        if count < 1:
            continue
        income = family[[INCOME]]
        neighbors = NearestNeighbors(n_neighbors=count).fit(income)
        # Omitting the query data makes sklearn exclude each shopper from their own peers.
        positions = neighbors.kneighbors(return_distance=False)
        peer_spending = family[SPEND].to_numpy()[positions]
        typical = pd.DataFrame(peer_spending, index=family.index).median(axis=1)
        comparisons.append(family.assign(typical=typical, gap=family[SPEND] - typical))

    print("\nWho spent far more or far less than similar shoppers?")
    print("  For each shopper, find up to 20 others with the same numbers of children "
          "and teens at home, taking those closest in income. Compare total spending "
          "with the middle spending amount among those peers.")
    if not comparisons:
        print("  There are too few usable records with matching family profiles.")
        return

    ranked = pd.concat(comparisons)
    print(f"  Compared {len(ranked):,} shoppers after setting aside flagged records, "
          "records missing income, household counts or total spending, and shoppers without peers.")
    for heading, examples in [
        ("Spent the most above peers", ranked.loc[ranked.gap.gt(0)].nlargest(5, "gap")),
        ("Spent the most below peers", ranked.loc[ranked.gap.lt(0)].nsmallest(5, "gap")),
    ]:
        print(f"  {heading}")
        if examples.empty:
            print("    No shoppers in this group.")
        for line, row in examples.iterrows():
            print(f"    Line {line:,} — income {row[INCOME]:,.0f}, "
                  f"children at home {row['KIDHOME']:.0f}, teens at home {row['TEENHOME']:.0f}. "
                  f"Spent {row[SPEND]:,.1f} vs. {row.typical:,.1f} for peers "
                  f"({row.gap:+,.1f}).")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2
    clean = review_records(customers)
    compare_spending(clean.dropna(subset=[INCOME, *FAMILY, SPEND]))


if __name__ == "__main__":
    main()
