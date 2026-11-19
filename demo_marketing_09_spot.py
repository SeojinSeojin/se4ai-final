"""Flag data to verify and compare spending with similar households."""

from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CATEGORIES = (
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS",
    "MNTFISHPRODUCTS", "MNTSWEETPRODUCTS",
)
SPENDING = (*CATEGORIES, "MNTGOLDPRODS", "MNTTOTAL", "MNTREGULARPRODS")
PEER_LIMIT = 25
MIN_PEERS = 10
INCOME_TOLERANCE = 0.20
MIN_SPENDING_GAP = 100
SHOW_LIMIT = 8


def spot_typos(records):
    incomes = [r["INCOME"] for _, r in records if r["INCOME"] != "?"]
    q1, _, q3 = quantiles(incomes, n=4)
    spread = q3 - q1
    low, high = max(0, q1 - 1.5 * spread), q3 + 1.5 * spread
    flagged = set()
    unusual_incomes = 0
    missing_incomes = 0
    print("Records to verify")
    print(f"  Income review range from the middle half of the file: {low:,.0f} to {high:,.0f}.")
    for line, record in records:
        income = record["INCOME"]
        issues = []
        if income == "?":
            missing_incomes += 1
        elif income <= 0 or income < low or income > high:
            unusual_incomes += 1
            issues.append(f"unusual income ({income:,})")
        for field in SPENDING:
            value = record[field]
            if value != "?" and value < 0:
                issues.append(f"{field} is negative ({value:,})")
        categories = [record[field] for field in CATEGORIES]
        total = record["MNTTOTAL"]
        if total != "?" and "?" not in categories and total != sum(categories):
            issues.append("reported total differs from the five category amounts")
        if issues:
            flagged.add(line)
            print(f"  CSV line {line:,}: {', '.join(issues)}.")
    print(f"  Unusual incomes: {unusual_incomes:,}.")
    print(f"  {len(flagged):,} records flagged for review. Missing income: {missing_incomes:,}.")
    if flagged and any(
        r["MNTREGULARPRODS"] != "?" and r["MNTREGULARPRODS"] < 0 for _, r in records
    ):
        print("  Negative regular-product spending can come from subtracting gold-product")
        print("  spending from the reported total. Check how that field was calculated.")
    return flagged


def compare_spending(records, flagged):
    families = defaultdict(list)
    for line, record in records:
        income, kids, teens, spending = (
            record[field] for field in ("INCOME", "KIDHOME", "TEENHOME", "MNTTOTAL")
        )
        if line not in flagged and "?" not in (income, kids, teens, spending):
            families[kids, teens].append((line, income, spending))

    higher, lower = [], []
    compared = 0
    for (kids, teens), household in families.items():
        for line, income, spending in household:
            peers = sorted(
                (abs(other_income - income), other_line, other_spending)
                for other_line, other_income, other_spending in household
                if other_line != line
                and abs(other_income - income) <= income * INCOME_TOLERANCE
            )[:PEER_LIMIT]
            if len(peers) < MIN_PEERS:
                continue
            compared += 1
            typical = median(peer[2] for peer in peers)
            gap = spending - typical
            result = (gap, line, income, kids, teens, spending, typical, len(peers))
            if gap >= MIN_SPENDING_GAP and spending >= 2 * typical:
                higher.append(result)
            elif gap <= -MIN_SPENDING_GAP and spending <= typical / 2:
                lower.append(result)

    print("\nCustomers who spend much more or less than similar households")
    print("  Spending is the reported total for wine, fruit, meat, fish and sweets.")
    print(f"  Each customer is compared with up to {PEER_LIMIT} other households with the")
    print("  same numbers of children and teens, using the closest incomes within 20%.")
    print(f"  {compared:,} customers had at least {MIN_PEERS} peers. "
          f"{len(records) - compared:,} were skipped for review flags, missing values or too few peers.")
    print(f"  A standout spent at least {MIN_SPENDING_GAP:,} more or less than the peer median")
    print("  and spent at least twice or at most half as much.")
    for label, results in (("Spending much more", higher), ("Spending much less", lower)):
        shown = sorted(results, key=lambda result: (-abs(result[0]), result[1]))[:SHOW_LIMIT]
        print(f"\n  {label}: {len(results):,} customers. Showing {len(shown)} with the largest gaps.")
        for gap, line, income, kids, teens, spending, typical, count in shown:
            print(f"    CSV line {line:,} | income {income:,} | children: {kids} | teens: {teens}")
            print(f"      Spent {spending:,} vs. {typical:,.1f} typical for {count} peers ({gap:+,.1f}).")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    records = [
        (line, dict(zip(table.names, row)))
        for line, row in enumerate(table.rows, start=2)
    ]
    print(f"Customer spending review for {len(records):,} records")
    print("CSV line numbers identify customers. The header is line 1.\n")
    flagged = spot_typos(records)
    compare_spending(records, flagged)


if __name__ == "__main__":
    main()
