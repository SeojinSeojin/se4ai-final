"""Review customer data quality and spending relative to comparable households."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FAMILY = ["KIDHOME", "TEENHOME"]
PRODUCTS = {
    "MNTWINES": "wine spending",
    "MNTFRUITS": "fruit spending",
    "MNTMEATPRODUCTS": "meat spending",
    "MNTFISHPRODUCTS": "fish spending",
    "MNTSWEETPRODUCTS": "sweets spending",
    "MNTGOLDPRODS": "gold-product spending",
    "MNTTOTAL": "total spending",
    "MNTREGULARPRODS": "regular-product spending",
}
REQUIRED = ["INCOME", *FAMILY, *PRODUCTS]


def load_customers():
    source = pd.read_csv(DATA, na_values=["?"], dtype=str)
    source.index = pd.RangeIndex(2, len(source) + 2, name="CSV line")
    numeric = [
        name for name in source.columns
        if name[0].isupper() and not name.endswith("X")
    ]
    customers = source[numeric].apply(pd.to_numeric, errors="coerce")
    customers = customers.replace([np.inf, -np.inf], np.nan)
    return source, customers


def review_records(source, customers):
    positive_income = customers.loc[customers["INCOME"] > 0, "INCOME"]
    low, high = positive_income.quantile([0.0025, 0.9975])
    print("1. Records to check for entry errors")
    print(f"Income review cutoffs are {low:,.0f} and {high:,.0f}, the outer 0.25% "
          "on each side of this file's positive incomes.")
    print("Unusual income can be real. Check the original record before correcting it.")

    flagged = []
    negative_spending = 0
    for line, row in customers.iterrows():
        reasons = []
        for column in REQUIRED:
            value = row[column]
            label = PRODUCTS.get(column, column)
            if pd.isna(value):
                raw = source.at[line, column]
                reasons.append(f"{label} missing" if pd.isna(raw)
                               else f"{label} unreadable ({raw!r})")
            elif column in PRODUCTS and value < 0:
                reasons.append(f"negative {label} ({value:,.0f})")
            elif column in FAMILY and (value < 0 or value % 1):
                reasons.append(f"invalid household count for {column} ({value:g})")
        if any(row[column] < 0 for column in PRODUCTS):
            negative_spending += 1
        income = row["INCOME"]
        if income <= 0:
            reasons.append(f"nonpositive income ({income:,.0f})")
        elif income < low or income > high:
            reasons.append(f"unusually {'low' if income < low else 'high'} income "
                           f"({income:,.0f})")
        if reasons:
            flagged.append(line)
            print(f"  CSV line {line} — " + ", ".join(reasons))

    print(f"{len(flagged):,} of {len(customers):,} records flagged, including "
          f"{negative_spending:,} with negative spending.")
    return flagged


def compare_spending(customers, flagged):
    eligible = customers.drop(index=flagged)
    comparisons = []
    for (children, teens), group in eligible.groupby(FAMILY):
        if len(group) < 16:
            continue
        income = group[["INCOME"]].to_numpy()
        # Fit on income only within each family group. With no query argument,
        # kneighbors returns other rows and excludes the customer being scored.
        model = NearestNeighbors(n_neighbors=min(30, len(group) - 1)).fit(income)
        distances, neighbors = model.kneighbors()
        spending = group["MNTTOTAL"].to_numpy()
        for position, line in enumerate(group.index):
            peer_positions = neighbors[position][distances[position] <= 0.2 * income[position, 0]]
            if len(peer_positions) < 15:
                continue
            low, median, high = np.quantile(spending[peer_positions], [0.1, 0.5, 0.9])
            actual = spending[position]
            comparisons.append({
                "line": line,
                "income": income[position, 0],
                "children": children,
                "teens": teens,
                "actual": actual,
                "median": median,
                "gap": actual - median,
                "low": low,
                "high": high,
                "peers": len(peer_positions),
            })

    print("\n2. Customers who spend much more or less than similar households")
    print("Spending uses the CSV's reported total, which excludes gold purchases.")
    print("Each customer is compared with their 15 to 30 closest-income peers within "
          "20% of their income and with the same numbers of children and teens at home.")
    print("A customer qualifies if spending is outside the middle 80% of their peers "
          "and at least 100 above or below the peer median, in the file's spending units.")
    print(f"Compared {len(comparisons):,} customers. Skipped {len(flagged):,} flagged "
          f"records and {len(eligible) - len(comparisons):,} with too few comparable peers.")

    higher = [row for row in comparisons if row["actual"] > row["high"] and row["gap"] >= 100]
    lower = [row for row in comparisons if row["actual"] < row["low"] and row["gap"] <= -100]
    for label, rows in [("Much higher spending", higher), ("Much lower spending", lower)]:
        print(f"\n{label} — {len(rows):,} customers (up to 10 largest gaps shown)")
        for row in sorted(rows, key=lambda row: abs(row["gap"]), reverse=True)[:10]:
            print("  CSV line {line} — income {income:,.0f}, {children:g} children, "
                  "{teens:g} teens. Spent {actual:,.0f} vs. peer median {median:,.0f} "
                  "({gap:+,.0f}). Peer middle 80% was {low:,.0f}–{high:,.0f} "
                  "across {peers} customers.".format(**row))


def main():
    source, customers = load_customers()
    print("Customer spending review for Sam")
    print("CSV line numbers count the header as line 1.\n")
    flagged = review_records(source, customers)
    compare_spending(customers, flagged)


if __name__ == "__main__":
    main()
