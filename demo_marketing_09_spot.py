"""Review suspect customer data and compare spending within similar households."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CATEGORIES = [
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
]
FAMILY = ["KIDHOME", "TEENHOME"]
AMOUNTS = {
    **dict(zip(CATEGORIES, ["wine", "fruit", "meat", "fish", "sweets", "gold products"])),
    "MNTTOTAL": "reported total",
    "MNTREGULARPRODS": "reported regular products",
}
INCOME_WINDOW = 10_000
MIN_PEERS = 10
MAX_PEERS = 25
DISPLAY_LIMIT = 10


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    customers = customers.rename(columns=lambda name: name.rstrip("+-"))
    for name in customers.columns:
        if name[0].isupper():
            values = pd.to_numeric(customers[name], errors="coerce")
            customers[name] = values.where(np.isfinite(values))
    # The export has no customer ID. Record 1 is the first row after the header.
    customers.index += 1
    return customers


def review_records(customers):
    print("1. Which records should Sam check for data errors?")
    positive_income = customers["INCOME"].where(customers["INCOME"] > 0)
    low, high = positive_income.quantile([0.005, 0.995])
    print(f"Income review covers the lowest and highest 0.5% of positive incomes "
          f"(below {low:,.0f} or above {high:,.0f}). Verify these with the source.")
    review = {}

    def flag(record, reason):
        review.setdefault(record, []).append(reason)

    income = customers["INCOME"]
    for record, value in income.items():
        if pd.isna(value):
            flag(record, "income missing or unreadable")
        elif value <= 0:
            flag(record, f"nonpositive income ({value:,.0f})")
        elif value < low or value > high:
            flag(record, f"unusually {'low' if value < low else 'high'} income ({value:,.0f})")

    for column, label in AMOUNTS.items():
        for record, value in customers.loc[customers[column] < 0, column].items():
            reason = f"negative spending for {label} ({value:,.0f})"
            if column == "MNTREGULARPRODS":
                total, gold = customers.loc[record, ["MNTTOTAL", "MNTGOLDPRODS"]]
                if value == total - gold:
                    reason += f", matching reported total {total:,.0f} minus gold {gold:,.0f}"
            flag(record, reason)

    category_total = customers[CATEGORIES[:-1]].sum(axis=1, min_count=len(CATEGORIES) - 1)
    regular = customers["MNTTOTAL"] - customers["MNTGOLDPRODS"]
    for reported, expected, label in [
        (customers["MNTTOTAL"], category_total, "reported total differs from the five non-gold categories"),
        (customers["MNTREGULARPRODS"], regular, "regular-products amount differs from reported total minus gold"),
    ]:
        inconsistent = reported.notna() & expected.notna() & ~np.isclose(reported, expected)
        for record in customers.index[inconsistent]:
            flag(record, f"{label} ({reported[record]:,.0f} vs {expected[record]:,.0f})")

    print(f"{len(review):,} records flagged for review.")
    for record, reasons in sorted(review.items()):
        print(f"  Record {record:,} — {', '.join(reasons)}")
    if not customers[CATEGORIES].lt(0).any().any():
        print("All recorded amounts in the six individual spending categories are nonnegative.")
    return customers.index.isin(review)


def compare_spending(customers, flagged):
    print("\n2. Which customers spend far more or far less than similar households?")
    print("Spending adds the six product categories, including gold products. "
          "Amounts use the units in the file.")
    print(f"Peers have the same numbers of children and teens at home. "
          f"We use up to {MAX_PEERS} other records with the closest incomes within "
          f"{INCOME_WINDOW:,}, with at least {MIN_PEERS} required.")
    family = customers[FAMILY]
    eligible = (
        ~flagged & customers["INCOME"].gt(0)
        & (family.ge(0) & family.mod(1).eq(0)).all(axis=1)
        & customers[CATEGORIES].ge(0).all(axis=1)
    )
    clean = customers.loc[eligible]
    spending = clean[CATEGORIES].sum(axis=1)
    comparisons = []
    for household, group in clean.groupby(FAMILY):
        if len(group) <= MIN_PEERS:
            continue
        incomes = group[["INCOME"]].to_numpy()
        model = NearestNeighbors(radius=INCOME_WINDOW).fit(incomes)
        # Omitting query data excludes each household's own record.
        neighbors = model.radius_neighbors(sort_results=True, return_distance=True)[1]
        amounts = spending.loc[group.index].to_numpy()
        for record, income, actual, positions in zip(group.index, incomes[:, 0], amounts, neighbors):
            if len(positions) < MIN_PEERS:
                continue
            peers = amounts[positions[:MAX_PEERS]]
            lower, typical, upper = np.quantile(peers, [0.10, 0.50, 0.90])
            comparisons.append((record, income, household, actual, typical, lower, upper, len(peers)))

    print(f"Compared {len(comparisons):,} records. Skipped {(~eligible).sum():,} with review "
          f"flags or unusable inputs and {len(clean) - len(comparisons):,} with too few peers.")
    print(f"Each list shows up to {DISPLAY_LIMIT} records outside the middle 80% "
          "of their peer spending, ranked by the difference from the peer median.")
    for name, direction in [("Far more", 1), ("Far less", -1)]:
        candidates = [
            row for row in comparisons
            if (row[3] > row[6] if direction > 0 else row[3] < row[5])
        ]
        candidates.sort(key=lambda row: (-direction * (row[3] - row[4]), row[0]))
        print(f"\n{name} than peers ({len(candidates):,} records)")
        for record, income, (kids, teens), actual, typical, lower, upper, count in candidates[:DISPLAY_LIMIT]:
            print(f"  Record {record:,} — income {income:,.0f}, children {kids:g}, teens {teens:g}, "
                  f"spent {actual:,.0f} vs typical {typical:,.0f} ({actual - typical:+,.0f}), "
                  f"peer range {lower:,.0f} to {upper:,.0f} ({count} peers)")
    print("\nThese comparisons describe past spending. Response and retention would need separate analysis.")


def main():
    customers = load_customers()
    print(f"Reviewed {len(customers):,} customer records. "
          "Record 1 is the first data row after the CSV header.\n")
    flagged = review_records(customers)
    compare_spending(customers, flagged)


if __name__ == "__main__":
    main()
