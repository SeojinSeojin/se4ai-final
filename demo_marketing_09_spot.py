"""Flag questionable records and compare spending with similar households."""

from pathlib import Path

import pandas as pd
from sklearn.neighbors import NearestNeighbors


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FAMILY = ["KIDHOME", "TEENHOME"]
SPENDING = {
    "MNTWINES": "wine spending",
    "MNTFRUITS": "fruit spending",
    "MNTMEATPRODUCTS": "meat spending",
    "MNTFISHPRODUCTS": "fish spending",
    "MNTSWEETPRODUCTS": "sweets spending",
    "MNTGOLDPRODS": "gold product spending",
    "MNTTOTAL": "total spending",
    "MNTREGULARPRODS": "regular-product spending",
}
PEER_LIMIT = 30
MIN_PEERS = 10
MAX_INCOME_GAP = 10_000
REPORT_LIMIT = 5


def load_customers():
    data = pd.read_csv(DATA, na_values="?")
    numeric = [
        name for name in data if name[0].isupper() and not name.endswith("X")
    ]
    customers = data[numeric].apply(pd.to_numeric, errors="coerce")
    customers.columns = customers.columns.str.rstrip("+-")
    customers.index = pd.RangeIndex(1, len(customers) + 1, name="record")
    return customers


def report_suspect_records(customers):
    income = customers["INCOME"]
    low, high = income[income > 0].quantile([0.005, 0.995])
    print("1. Records to check for possible data errors")
    print(f"Income review cutoffs (outer 0.5% on each side): {low:,.0f} and {high:,.0f}.")
    required = ["INCOME", *FAMILY, "MNTTOTAL"]
    excluded = []
    for record, row in customers.iterrows():
        reasons = []
        if pd.notna(row.INCOME):
            if row.INCOME <= 0:
                reasons.append(f"nonpositive income ({row.INCOME:,.0f})")
            elif not low <= row.INCOME <= high:
                reasons.append(f"unusually {'low' if row.INCOME < low else 'high'} "
                               f"income ({row.INCOME:,.0f})")
        for column, label in SPENDING.items():
            if row[column] < 0:
                reasons.append(f"negative {label} ({row[column]:,.0f})")
                if column == "MNTREGULARPRODS":
                    reasons.append(f"reported total {row.MNTTOTAL:,.0f}, "
                                   f"gold products {row.MNTGOLDPRODS:,.0f}")
        for column, label in zip(FAMILY, ["number of kids", "number of teens"]):
            count = row[column]
            if pd.notna(count) and (count < 0 or count % 1 != 0):
                reasons.append(f"invalid {label} ({count:g})")
        if row[required].isna().any():
            reasons.append("missing or unreadable income, household counts, or total spending")
        if reasons:
            excluded.append(record)
            print(f"  Record {record}: {', '.join(reasons)}")
    print(f"{len(excluded)} of {len(customers):,} records flagged for review. "
          "Unusual values can be genuine.")
    return customers.drop(index=excluded)


def compare_spending(customers):
    comparisons = []
    for (kids, teens), group in customers.groupby(FAMILY):
        peer_count = min(PEER_LIMIT, len(group) - 1)
        if peer_count < MIN_PEERS:
            continue
        incomes = group[["INCOME"]]
        # Without a query array, kneighbors excludes each fitted row from its own peers.
        neighbors = NearestNeighbors(n_neighbors=peer_count).fit(incomes)
        positions = neighbors.kneighbors(return_distance=False)
        for (record, customer), peer_positions in zip(group.iterrows(), positions):
            peers = group.iloc[peer_positions]
            peers = peers[(peers.INCOME - customer.INCOME).abs() <= MAX_INCOME_GAP]
            if len(peers) < MIN_PEERS:
                continue
            typical = peers.MNTTOTAL.median()
            low, high = peers.MNTTOTAL.quantile([0.10, 0.90])
            comparisons.append({
                "record": record,
                "income": customer.INCOME,
                "kids": kids,
                "teens": teens,
                "actual": customer.MNTTOTAL,
                "typical": typical,
                "gap": customer.MNTTOTAL - typical,
                "low": low,
                "high": high,
                "peers": len(peers),
                "peer_income_low": peers.INCOME.min(),
                "peer_income_high": peers.INCOME.max(),
            })
    return pd.DataFrame(comparisons)


def report_spending(customers):
    print("\n2. Who spends much more or less than similar households?")
    print("Each customer is compared with up to 30 other records with the same "
          "numbers of kids and teens and the closest incomes, within "
          f"{MAX_INCOME_GAP:,} of the customer's income.")
    print("Spending uses the CSV's reported total, which excludes gold products. "
          "Flagged records are left out.")
    results = compare_spending(customers)
    print(f"Compared {len(results):,} of {len(customers):,} eligible records "
          f"with at least {MIN_PEERS} peers.")
    if results.empty:
        return
    for label, candidates, ascending in [
        ("Much more", results[results.actual > results.high], False),
        ("Much less", results[results.actual < results.low], True),
    ]:
        print(f"\n{label} ({len(candidates):,} beyond the peer cutoff, "
              f"showing up to {REPORT_LIMIT} with the biggest gaps)")
        for row in candidates.sort_values("gap", ascending=ascending).head(REPORT_LIMIT).itertuples():
            print(f"  Record {row.record}: income {row.income:,.0f}, "
                  f"kids at home {row.kids:.0f}, teens at home {row.teens:.0f}. "
                  f"Spent {row.actual:,.0f} vs. a typical {row.typical:,.1f} "
                  f"({row.gap:+,.1f}) among {row.peers} peers. "
                  f"Peer incomes: {row.peer_income_low:,.0f} to {row.peer_income_high:,.0f}. "
                  f"Middle 80% of peer spending: {row.low:,.0f} to {row.high:,.0f}.")


def main():
    customers = load_customers()
    print("Record numbers count from the first customer after the CSV header.")
    eligible = report_suspect_records(customers)
    report_spending(eligible)


if __name__ == "__main__":
    main()
