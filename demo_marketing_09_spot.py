"""Flag suspect records and compare spending among similar households."""

import pandas as pd
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import DATA, OTHER_PRODUCTS

PRODUCT_SPEND = ["MNTWINES", *OTHER_PRODUCTS]
FAMILY = ["KIDHOME", "TEENHOME"]
PEERS = 15
MAX_INCOME_GAP = 10_000


def show_suspect_records(customers):
    print("1. Which records should Sam check for possible typos?")
    print("CSV line numbers count the header as line 1.")
    income = customers["INCOME"]
    low, high = income[income.gt(0)].quantile([0.0025, 0.9975])
    unusual_income = income.le(0) | income.lt(low) | income.gt(high)
    spending = customers[[*PRODUCT_SPEND, "MNTTOTAL", "MNTREGULARPRODS"]]
    negative = spending.lt(0)
    suspect = unusual_income | negative.any(axis=1)
    print(f"Income review covers nonpositive values and the outer 0.25% at each end")
    print(f"of positive recorded incomes (below {low:,.0f} or above {high:,.0f}).")
    print("Extreme incomes can be genuine. Check negative amounts against the source,")
    print("including how regular-product spending was calculated.")
    for line in customers.index[suspect]:
        reasons = []
        if unusual_income.loc[line]:
            reasons.append(f"unusual income {income.loc[line]:,.0f}")
        for field in negative.columns[negative.loc[line]]:
            label = {"MNTTOTAL": "reported total", "MNTREGULARPRODS": "regular-product spend"}
            reasons.append(f"negative {label.get(field, field)} ({spending.at[line, field]:,.0f})")
        print(f"  CSV line {line}: {', '.join(reasons)}")
    if not suspect.any():
        print("  No records flagged.")
    return suspect


def show_spending_gaps(customers):
    print("\n2. Who spends much more or less than similar households?")
    print(f"We compare each customer with the median spend of the {PEERS} closest")
    print("other customers by income, with the same counts of children and teens.")
    print(f"Each peer must be within {MAX_INCOME_GAP:,} in income. Spending adds the six")
    print("product categories, including wine. Flagged and incomplete rows are skipped.")
    complete = customers.dropna(subset=["INCOME", *FAMILY, *PRODUCT_SPEND]).copy()
    complete["spend"] = complete[PRODUCT_SPEND].sum(axis=1)
    comparisons = []
    for _, group in complete.groupby(FAMILY):
        if len(group) <= PEERS:
            continue
        neighbors = NearestNeighbors(n_neighbors=PEERS).fit(group[["INCOME"]])
        # With no query passed, scikit-learn leaves each customer out of their peer set.
        distances, positions = neighbors.kneighbors()
        close = distances[:, -1] <= MAX_INCOME_GAP
        peers = group["spend"].to_numpy()[positions[close]]
        typical = pd.DataFrame(peers).median(axis=1).to_numpy()
        comparisons.append(group.loc[close].assign(typical=typical))
    if not comparisons or all(group.empty for group in comparisons):
        print("  No customers have enough eligible peers.")
        return

    ranked = pd.concat(comparisons)
    ranked["gap"] = ranked["spend"] - ranked["typical"]
    print(f"Compared {len(ranked):,} of {len(complete):,} complete, unflagged records.")
    for title, sign in [("More than peers", 1), ("Less than peers", -1)]:
        print(f"\n  {title} (up to five largest gaps)")
        leaders = ranked.loc[ranked["gap"].mul(sign).gt(0)].sort_values(
            "gap", ascending=sign < 0, kind="stable"
        ).head(5)
        if leaders.empty:
            print("  No customers in this direction.")
        for line, row in leaders.iterrows():
            print(f"  CSV line {line} | income {row['INCOME']:,.0f} | "
                  f"children {row['KIDHOME']:.0f}, teens {row['TEENHOME']:.0f} | "
                  f"spent {row['spend']:,.0f} vs. peer median {row['typical']:,.0f} "
                  f"({row['gap']:+,.0f})")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2
    suspect = show_suspect_records(customers)
    show_spending_gaps(customers.loc[~suspect])


if __name__ == "__main__":
    main()
