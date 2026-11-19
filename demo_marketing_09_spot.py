"""Flag records for review and compare customer spending with similar households."""

from collections import defaultdict
from math import ceil, isfinite
from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PRODUCTS = (
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS",
    "MNTFISHPRODUCTS", "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
)
FAMILY = ("KIDHOME", "TEENHOME")
SPENDING = (*PRODUCTS, "MNTTOTAL", "MNTREGULARPRODS")
PEER_LIMIT = 30
MIN_PEERS = 10
INCOME_TOLERANCE = 0.25
MIN_SPENDING_GAP = 100
DISPLAY_LIMIT = 10


def number(value):
    return type(value) in (int, float) and isfinite(value)


def review_records(records):
    incomes = sorted(row["INCOME"] for _, row in records
                     if number(row["INCOME"]) and row["INCOME"] > 0)
    tail_size = ceil(len(incomes) * 0.005)
    low, high = (incomes[tail_size - 1], incomes[-tail_size]) if incomes else (0, 0)
    flagged, usable = [], []
    for line, row in records:
        reasons = []
        income = row["INCOME"]
        if not number(income) or income <= 0:
            reasons.append(f"income missing or invalid ({income})")
        elif income <= low or income >= high:
            reasons.append(f"income {income:,} is unusually low or high for this file")

        for name in FAMILY:
            value = row[name]
            if not number(value) or value < 0 or value % 1:
                reasons.append(f"missing or invalid household count in {name} ({value})")

        for name in SPENDING:
            value = row[name]
            if not number(value):
                reasons.append(f"missing or invalid spending in {name} ({value})")
            elif value < 0:
                label = "reported regular-product spending" if name == "MNTREGULARPRODS" else name
                reasons.append(f"negative {label} ({value:,})")

        if reasons:
            flagged.append((line, reasons))
        else:
            family = tuple(row[name] for name in FAMILY)
            spend = sum(row[name] for name in PRODUCTS)
            usable.append((line, income, family, spend))
    return flagged, usable


def compare_spending(customers):
    families = defaultdict(list)
    for customer in customers:
        families[customer[2]].append(customer)

    higher, lower = [], []
    compared = 0
    for line, income, family, spend in customers:
        peers = sorted(
            (peer for peer in families[family]
             if peer[0] != line and abs(peer[1] - income) <= income * INCOME_TOLERANCE),
            key=lambda peer: (abs(peer[1] - income), peer[0]),
        )[:PEER_LIMIT]
        if len(peers) < MIN_PEERS:
            continue
        compared += 1
        peer_spending = [peer[3] for peer in peers]
        typical = median(peer_spending)
        deciles = quantiles(peer_spending, n=10, method="inclusive")
        bottom, top = deciles[0], deciles[-1]
        gap = spend - typical
        if abs(gap) < MIN_SPENDING_GAP or bottom <= spend <= top:
            continue
        # Rank by how far the spend goes beyond the peer range on its own side.
        edge = top if gap > 0 else bottom
        score = abs(spend - edge) / max(abs(edge - typical), MIN_SPENDING_GAP)
        result = (score, line, income, family, spend, typical, gap, bottom, top, len(peers))
        (higher if gap > 0 else lower).append(result)
    return compared, higher, lower


def print_examples(title, results):
    print(f"\n{title} ({len(results):,} flagged, up to {DISPLAY_LIMIT} shown)")
    if not results:
        print("  No customers met the comparison rule.")
        return
    print("  CSV line | Income  | Kids/teens | Spent  | Peer median | Gap    | Peer 10–90% | Peers")
    ranked = sorted(results, key=lambda result: (-result[0], result[1]))
    for _, line, income, family, spend, typical, gap, bottom, top, count in ranked[:DISPLAY_LIMIT]:
        kids, teens = family
        print(f"  {line:8} | {income:7,.0f} | {kids:4.0f}/{teens:<5.0f} | "
              f"{spend:6,.0f} | {typical:11,.0f} | {gap:+6,.0f} | "
              f"{bottom:5,.0f}–{top:<5,.0f} | {count:5}")

    if len(ranked) > DISPLAY_LIMIT:
        print("  Other flagged CSV lines in ascending order")
        lines = sorted(result[1] for result in ranked[DISPLAY_LIMIT:])
        for start in range(0, len(lines), 15):
            print("  " + ", ".join(map(str, lines[start:start + 15])))


def main():
    source = ezr.csv(str(DATA))
    columns = ezr.Tbl([next(source)]).cols
    records = [
        (line, {col.txt: row[col.at] for col in columns.values()})
        for line, row in enumerate(source, start=2)
    ]
    flagged, customers = review_records(records)

    print("1. Customer records to verify")
    print(f"Reviewed {len(records):,} records and flagged {len(flagged):,}. "
          "The file has no customer IDs, so use the CSV line number (header is line 1).")
    print("The income screen checks the lowest and highest 0.5%, including ties at the cutoffs.")
    print("An unusual income can be genuine. Check negative spending against the source.")
    for line, reasons in flagged:
        print(f"  Line {line:,} — " + ", ".join(reasons))
    if not flagged:
        print("  No records met the review rules.")

    print("\n2. Customers who spend much more or less than similar households")
    print("Spending adds the six product categories, including gold products.")
    print(f"Peers have the same numbers of children and teens at home. We use up to "
          f"{PEER_LIMIT} closest incomes within {INCOME_TOLERANCE:.0%} of the customer's "
          f"income and require at least {MIN_PEERS} other customers.")
    print(f"We flag spending outside the middle 80% of peer spending when the gap "
          f"from the peer median is at least {MIN_SPENDING_GAP}.")
    compared, higher, lower = compare_spending(customers)
    print(f"Compared {compared:,} customers. Excluded {len(flagged):,} flagged records "
          f"and {len(customers) - compared:,} with too few peers.")
    print_examples("Spent much more", higher)
    print_examples("Spent much less", lower)


if __name__ == "__main__":
    main()
