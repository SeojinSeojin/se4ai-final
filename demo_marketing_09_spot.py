"""Flag questionable customer records and compare spending with local peers."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FAMILY = ["KIDHOME", "TEENHOME"]
PRODUCTS = {
    "MNTWINES": "wine",
    "MNTFRUITS": "fruit",
    "MNTMEATPRODUCTS": "meat",
    "MNTFISHPRODUCTS": "fish",
    "MNTSWEETPRODUCTS": "sweets",
    "MNTGOLDPRODS": "gold products",
}
TOTAL = "MNTTOTAL"
REGULAR = "MNTREGULARPRODS"
PEER_LIMIT = 30
MIN_PEERS = 15
INCOME_GAP = 15_000


def read_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    numeric = [name for name in customers if name[0].isupper()]
    customers[numeric] = customers[numeric].apply(pd.to_numeric, errors="coerce")
    customers[numeric] = customers[numeric].replace([np.inf, -np.inf], np.nan)
    # The CSV has no customer ID. The first record is on row 2.
    customers.index = pd.RangeIndex(2, len(customers) + 2, name="CSV row")
    return customers


def review_records(customers):
    positive_income = customers.loc[customers.INCOME.gt(0), "INCOME"]
    low, high = positive_income.quantile([0.005, 0.995])
    print("1. Customer records to verify")
    print(f"   Income review range: {low:,.0f} to {high:,.0f} "
          "(middle 99% of positive incomes). Extreme values may be genuine.")
    print("   A negative regular-products figure can come from subtracting gold "
          "products from the reported total. Check how that field was calculated.")

    flagged = []
    spending = {**PRODUCTS, TOTAL: "reported total", REGULAR: "regular products"}
    for row, record in customers.iterrows():
        reasons = []
        income = record.INCOME
        if pd.notna(income) and (income <= 0 or income < low or income > high):
            reasons.append(f"unusual income ({income:,.0f})")
        for column, label in spending.items():
            if record[column] < 0:
                reasons.append(f"negative {label} spending ({record[column]:,.0f})")
        for column, label in zip(FAMILY, ["children", "teens"]):
            count = record[column]
            if pd.notna(count) and (count < 0 or count % 1 != 0):
                reasons.append(f"invalid number of {label} at home ({count:g})")
        required = ["INCOME", *FAMILY, TOTAL]
        missing = [column for column in required if pd.isna(record[column])]
        if missing:
            reasons.append("missing or unreadable " + ", ".join(missing))
        if reasons:
            flagged.append(row)
            print(f"   Row {row}: " + "; ".join(reasons))
    print(f"   {len(flagged):,} of {len(customers):,} records to verify.")
    return flagged


def compare_spending(customers):
    higher, lower = [], []
    compared = 0
    for (children, teens), group in customers.groupby(FAMILY):
        if len(group) <= MIN_PEERS:
            continue
        incomes = group[["INCOME"]].to_numpy(dtype=float)
        totals = group[TOTAL].to_numpy(dtype=float)
        neighbors = NearestNeighbors(
            n_neighbors=min(PEER_LIMIT, len(group) - 1)
        ).fit(incomes)
        # A training-set query with no X automatically excludes the record itself.
        distances, indices = neighbors.kneighbors()
        for i, row in enumerate(group.index):
            peers = totals[indices[i][distances[i] <= INCOME_GAP]]
            if len(peers) < MIN_PEERS:
                continue
            compared += 1
            low, median, high = np.percentile(peers, [5, 50, 95])
            actual = totals[i]
            gap = actual - median
            result = (gap, row, actual, median, incomes[i, 0], children, teens, len(peers))
            if actual > high and actual >= 2 * median and gap >= 100:
                higher.append(result)
            elif actual < low and actual <= median / 2 and gap <= -100:
                lower.append(result)

    print("\n2. Customers spending much more or less than comparable households")
    print("   Compared reported total spending with up to 30 customers with the "
          "same numbers of children and teens at home and the closest incomes.")
    print("   The reported total covers wine, fruit, meat, fish, and sweets.")
    print(f"   Peers had to be within {INCOME_GAP:,} in income. "
          f"Each comparison needed at least {MIN_PEERS} peers.")
    print("   Listed customers spend outside their peers' middle 90%, at least "
          "100 above or below the peer median, and at least twice or at most half that median.")
    print(f"   Compared {compared:,} customers after screening. "
          f"{len(customers) - compared:,} screened customers had too few peers.")
    for label, results in [("Much more", higher), ("Much less", lower)]:
        print(f"\n   {label} ({len(results):,} customers)")
        for gap, row, actual, median, income, children, teens, count in sorted(
            results, key=lambda result: (-abs(result[0]), result[1])
        ):
            print(f"   Row {row}: spent {actual:,.0f}, peer median {median:,.1f} "
                  f"({gap:+,.1f}) | income {income:,.0f}, "
                  f"{children:g} children, {teens:g} teens, {count} peers")
    print("\n   Row numbers include the CSV header. These are historical spending comparisons.")


def main():
    customers = read_customers()
    flagged = review_records(customers)
    compare_spending(customers.drop(index=flagged))


if __name__ == "__main__":
    main()
