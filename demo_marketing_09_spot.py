"""Find records to verify and unusually high or low spending among peers."""

from pathlib import Path

import pandas as pd
from sklearn.neighbors import NearestNeighbors


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FAMILY = ["KIDHOME", "TEENHOME"]
PEERS = 30
MIN_PEERS = 10
REPORT_LIMIT = 10


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index = pd.RangeIndex(2, len(customers) + 2, name="CSV row")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
    return customers


def report_data_checks(customers):
    spending = [name for name in customers if name.startswith("MNT")]
    fields = ["INCOME", *FAMILY, *spending]
    valid_income = customers["INCOME"].where(customers["INCOME"] > 0)
    low, high = valid_income.quantile([0.01, 0.99])
    unusual_income = (valid_income < low) | (valid_income > high)
    negative_spending = customers[spending].lt(0)
    missing = customers[fields].isna()
    bad_family = customers[FAMILY].lt(0) | customers[FAMILY].mod(1).ne(0)
    flagged = (
        unusual_income | customers["INCOME"].le(0) | negative_spending.any(axis=1)
        | missing.any(axis=1) | bad_family.any(axis=1)
    )

    print("1. Customer records to verify")
    print(f"CSV row numbers start at 2 because row 1 contains the headers.")
    print(f"Found {flagged.sum():,} records to review, including "
          f"{negative_spending.any(axis=1).sum():,} with negative spending.")
    print(f"Income review cutoffs are {low:,.2f} and {high:,.2f}, "
          "the bottom and top 1% of positive incomes. Check these against the source.")
    for number, row in customers.loc[flagged].iterrows():
        reasons = []
        if unusual_income.at[number] or row["INCOME"] <= 0:
            reasons.append(f"unusual income {row['INCOME']:,.0f}")
        for name in spending:
            if negative_spending.at[number, name]:
                label = "regular-product spending" if name == "MNTREGULARPRODS" else name
                reasons.append(f"negative {label} ({row[name]:,.0f})")
        for name in fields:
            if missing.at[number, name]:
                reasons.append(f"{name} missing or unreadable")
            elif name in FAMILY and bad_family.at[number, name]:
                reasons.append(f"invalid {name} count ({row[name]:g})")
        print(f"  Row {number} | " + ", ".join(reasons))
    return customers.loc[~flagged]


def compare_spending(customers):
    comparisons = []
    for _, group in customers.groupby(FAMILY):
        peer_count = min(PEERS, len(group) - 1)
        if peer_count < MIN_PEERS:
            continue
        # With no query data passed, scikit-learn excludes each customer from
        # their own neighbors. Only income varies within each family group.
        neighbors = NearestNeighbors(n_neighbors=peer_count).fit(group[["INCOME"]])
        positions = neighbors.kneighbors(return_distance=False)
        spending = group["MNTTOTAL"].to_numpy()
        incomes = group["INCOME"].to_numpy()
        for (number, row), peers in zip(group.iterrows(), positions):
            low, median, high = pd.Series(spending[peers]).quantile([0.1, 0.5, 0.9])
            actual = row["MNTTOTAL"]
            gap = max(actual - high, low - actual, 0)
            comparisons.append({
                "row": number, "income": row["INCOME"], "kids": int(row["KIDHOME"]),
                "teens": int(row["TEENHOME"]), "actual": actual, "median": median,
                "low": low, "high": high, "gap": gap, "peers": peer_count,
                "peer_min": incomes[peers].min(), "peer_max": incomes[peers].max(),
            })
    return comparisons


def report_spending(customers, comparisons):
    print("\n2. Customers who spend far more or far less than similar households")
    print("Spending uses the recorded total (MNTTOTAL). Amounts are in the CSV's units.")
    print(f"Peers have the same numbers of children and teens at home. "
          f"Each comparison uses the closest {MIN_PEERS} to {PEERS} other customers by income.")
    print(f"Compared {len(comparisons):,} customers after excluding records flagged above. "
          f"{len(customers) - len(comparisons):,} had too few peers.")
    print("The typical range is the middle 80% of peer spending. "
          "The lists show the largest gaps beyond that range.")
    for title, is_outside in [
        ("Spent far more", lambda row: row["actual"] > row["high"]),
        ("Spent far less", lambda row: row["actual"] < row["low"]),
    ]:
        ranked = sorted(
            (row for row in comparisons if is_outside(row)),
            key=lambda row: (-row["gap"], row["row"]),
        )
        print(f"\n{title} ({min(REPORT_LIMIT, len(ranked))} shown of {len(ranked):,} outside the range)")
        for row in ranked[:REPORT_LIMIT]:
            print(
                f"  Row {row['row']} | spent {row['actual']:,.0f} | "
                f"peer median {row['median']:,.0f}, typical range {row['low']:,.0f}–{row['high']:,.0f} | "
                f"income {row['income']:,.0f}, {row['kids']} children, {row['teens']} teens | "
                f"{row['peers']} peers with incomes {row['peer_min']:,.0f}–{row['peer_max']:,.0f}"
            )


def main():
    customers = load_customers()
    reviewed = report_data_checks(customers)
    report_spending(reviewed, compare_spending(reviewed))


if __name__ == "__main__":
    main()
