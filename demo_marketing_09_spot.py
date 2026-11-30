"""Flag questionable records and compare grocery and wine spending with peers."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FAMILY = ["KIDHOME", "TEENHOME"]
GROCERY = [
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS",
]
SPENDING = [*GROCERY, "MNTGOLDPRODS", "MNTTOTAL", "MNTREGULARPRODS"]
MAX_PEERS = 30
MIN_PEERS = 10
MIN_GAP = 100


def load_customers():
    customers = pd.read_csv(DATA, na_values=["?"])
    customers.index = pd.RangeIndex(2, len(customers) + 2, name="CSV line")
    numeric = {
        name: name.rstrip("+-")
        for name in customers
        if name[0].isupper() and not name.endswith("X")
    }
    return customers[list(numeric)].rename(columns=numeric).apply(
        pd.to_numeric, errors="coerce"
    )


def flag_records(customers):
    flags = {}
    for line, customer in customers.iterrows():
        reasons = []
        for field in ["INCOME", *FAMILY, *SPENDING]:
            value = customer[field]
            if pd.isna(value):
                reasons.append(f"{field} is missing or unreadable")
            elif value < 0:
                reasons.append(f"{field} is negative ({value:,.0f})")
        if customer.INCOME == 0:
            reasons.append("recorded income is zero")
        if customer[FAMILY].dropna().mod(1).ne(0).any():
            reasons.append("a child or teen count is fractional")
        if customer[[*GROCERY, "MNTTOTAL"]].notna().all():
            if not np.isclose(customer[GROCERY].sum(), customer.MNTTOTAL):
                reasons.append("grocery and wine spending does not add up to the recorded total")
        if reasons:
            flags[line] = reasons

    positive_income = customers.loc[customers.INCOME.gt(0), "INCOME"]
    lower, upper = np.log(positive_income).quantile([0.25, 0.75])
    spread = upper - lower
    low_limit, high_limit = np.exp([lower - 3 * spread, upper + 3 * spread])
    for line, income in positive_income.items():
        if income < low_limit or income > high_limit:
            description = "unusually low" if income < low_limit else "unusually high"
            flags.setdefault(line, []).append(f"{description} income ({income:,.0f})")
    return flags, low_limit, high_limit


def compare_spending(customers):
    comparisons = []
    for _, group in customers.groupby(FAMILY):
        peer_count = min(MAX_PEERS, len(group) - 1)
        if peer_count < MIN_PEERS:
            continue
        income = group[["INCOME"]].to_numpy()
        # Query the fitted samples without passing X so each row excludes itself.
        peers = NearestNeighbors(n_neighbors=peer_count).fit(income)
        neighbor_indices = peers.kneighbors(return_distance=False)
        totals = group.MNTTOTAL.to_numpy()
        for line, actual, indices in zip(group.index, totals, neighbor_indices):
            low, typical, high = np.percentile(totals[indices], [10, 50, 90])
            gap = actual - typical
            comparisons.append((line, actual, typical, gap, low, high, peer_count))
    return comparisons


def main():
    customers = load_customers()
    flags, low_limit, high_limit = flag_records(customers)
    print(f"1. Records to verify ({len(flags):,} of {len(customers):,})")
    print("Line numbers refer to the CSV, with the header on line 1.")
    print(
        f"The income check flags positive incomes outside {low_limit:,.0f}–"
        f"{high_limit:,.0f}, a wide range estimated from this file."
    )
    for line, reasons in sorted(flags.items()):
        print(f"  Line {line}: {', '.join(reasons)}.")
    if flags:
        print("Check these entries against the source before relying on them.")

    comparisons = compare_spending(customers.drop(index=list(flags)))
    skipped = len(customers) - len(flags) - len(comparisons)
    print("\n2. Customers spending much more or less than similar households")
    print(
        f"Compared {len(comparisons):,} customers on recorded grocery and wine spending. "
        f"Held out {len(flags):,} flagged records and skipped {skipped:,} "
        f"with fewer than {MIN_PEERS} comparable households."
    )
    print(
        f"Peers have the same numbers of children and teens at home and the closest "
        f"incomes (up to {MAX_PEERS} other customers)."
    )
    print(
        f"A large gap is at least {MIN_GAP} spending units from the peer median "
        "and outside the middle 80% of peer spending."
    )
    more = [row for row in comparisons if row[3] >= MIN_GAP and row[1] > row[5]]
    less = [row for row in comparisons if row[3] <= -MIN_GAP and row[1] < row[4]]
    for label, rows in [("Much more", more), ("Much less", less)]:
        print(f"\n{label} ({len(rows):,} customers, largest gaps first)")
        for line, actual, typical, gap, low, high, count in sorted(
            rows, key=lambda row: (-abs(row[3]), row[0])
        ):
            customer = customers.loc[line]
            print(
                f"  Line {line}: income {customer.INCOME:,.0f}, "
                f"children at home {customer.KIDHOME:.0f}, teens at home {customer.TEENHOME:.0f}. "
                f"Spent {actual:,.0f} vs. a typical {typical:,.0f} ({gap:+,.0f}). "
                f"Middle 80% of {count} peers: {low:,.0f}–{high:,.0f}."
            )


if __name__ == "__main__":
    main()
