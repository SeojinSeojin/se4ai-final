"""Flag unusual records and compare spending with similar households."""

import pandas as pd
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import load_customers


FAMILY = ["KIDHOME", "TEENHOME"]
PEERS = 10


def spot_records(customers):
    print("\nWhich records should we check for possible typos?")
    spending = customers.filter(regex=r"^MNT")
    negative = spending.lt(0)
    income = customers["INCOME"]
    low, high = income[income.gt(0)].quantile([0.005, 0.995])
    unusual_income = income.lt(low) | income.gt(high)
    flagged = negative.any(axis=1) | unusual_income

    print(f"  {flagged.sum():,} rows to review. Look for negative spending and incomes in")
    print(f"  the lowest or highest half-percent (below {low:,.0f} or above {high:,.0f}).")
    print("  An unusual income can be genuine. Check these values against the source.")
    print("  MNTREGULARPRODS is the recorded regular-product spending field.")
    for row in customers.index[flagged]:
        values = [f"income {income.at[row]:,.0f}"] if unusual_income.at[row] else []
        values.extend(
            f"{column} = {spending.at[row, column]:,.0f}"
            for column in negative.columns[negative.loc[row]]
        )
        print(f"    Row {row:,} ({', '.join(values)})")
    return flagged


def compare_spending(customers, flagged):
    print("\nWho spends much more or less than similar households?")
    eligible = customers.loc[~flagged].dropna(subset=["INCOME", *FAMILY, "MNTTOTAL"])
    comparisons = []
    for _, group in eligible.groupby(FAMILY):
        if len(group) <= PEERS:
            continue
        neighbors = NearestNeighbors(n_neighbors=PEERS).fit(group[["INCOME"]])
        # Calling without a query excludes each customer from their own peer set.
        indices = neighbors.kneighbors(return_distance=False)
        typical = pd.DataFrame(group["MNTTOTAL"].to_numpy()[indices]).median(axis=1)
        comparisons.append(group.assign(Typical=typical.to_numpy()))

    if not comparisons:
        print("  Too few complete, unflagged records with matching family sizes.")
        return

    compared = pd.concat(comparisons)
    gap = compared["MNTTOTAL"] - compared["Typical"]
    print(f"  Compared {len(compared):,} customers. For each one, typical spending is")
    print(f"  the median among the {PEERS} other customers closest in income with the")
    print("  same numbers of young children and teenagers at home.")
    print("  We use recorded total spending (excluding gold products) and leave out")
    print("  flagged rows, rows missing comparison values, and groups with too few peers.")
    print("  Here are up to five customers in each direction, ranked by spending gap.")
    for label, rows in [
        ("Spent more", gap[gap.gt(0)].nlargest(5)),
        ("Spent less", gap[gap.lt(0)].nsmallest(5)),
    ]:
        print(f"\n  {label}")
        if rows.empty:
            print("    No customers in this group.")
        for row, difference in rows.items():
            customer = compared.loc[row]
            print(
                f"    Row {row:,} spent {customer['MNTTOTAL']:,.0f} vs "
                f"{customer['Typical']:,.1f} typical ({difference:+,.1f}). "
                f"Income {customer['INCOME']:,.0f}, young children at home {customer['KIDHOME']:g}, "
                f"teenagers at home {customer['TEENHOME']:g}."
            )


def main():
    customers = load_customers()
    print("CSV row numbers count the header as row 1.")
    flagged = spot_records(customers)
    compare_spending(customers, flagged)


if __name__ == "__main__":
    main()
