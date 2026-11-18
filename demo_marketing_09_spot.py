"""Flag questionable records and compare spending with similar households."""

from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

import ezr


def flag_records(source):
    income_at = source.names.index("INCOME")
    spending = [(i, name) for i, name in enumerate(source.names) if name.startswith("MNT")]
    incomes = [row[income_at] for row in source.rows if row[income_at] != "?"]
    low = 10_000
    q1, _, q3 = quantiles(incomes, method="inclusive")
    high = q3 + 1.5 * (q3 - q1)
    flagged = set()
    print("Which records should Sam check for possible entry errors?")
    print(f"  Review incomes below {low:,} or above {high:,.2f}, and any negative spending.")
    print("  The low cutoff is a review rule. The high cutoff is based on the spread")
    print("  of the middle half of recorded incomes. Unusual values may be genuine.")
    for record, row in enumerate(source.rows, 1):
        income = row[income_at]
        reasons = []
        if income != "?" and (income < low or income > high):
            reasons.append(f"unusual income {income:,g}")
        reasons.extend(f"{name} {row[i]:,g}" for i, name in spending
                       if row[i] != "?" and row[i] < 0)
        if reasons:
            flagged.add(record)
            print(f"  Record {record:,} — " + ", ".join(reasons))
    print(f"  {len(flagged):,} records to review. MNTREGULARPRODS is the recorded")
    print("  regular-products spending field.")
    return flagged


def compare_spending(source, flagged):
    fields = ("INCOME", "KIDHOME", "TEENHOME", "MNTTOTAL")
    indices = [source.names.index(name) for name in fields]
    families = defaultdict(list)
    for record, row in enumerate(source.rows, 1):
        income, kids, teens, spend = (row[i] for i in indices)
        if record not in flagged and "?" not in (income, kids, teens, spend):
            families[kids, teens].append((record, income, spend))

    higher, lower = [], []
    compared = 0
    for (kids, teens), customers in families.items():
        for record, income, spend in customers:
            nearest = sorted((abs(other_income - income), peer, other_spend)
                             for peer, other_income, other_spend in customers
                             if peer != record and abs(other_income - income) <= 0.2 * income)
            peer_spend = [amount for _, _, amount in nearest[:30]]
            if len(peer_spend) < 10:
                continue
            compared += 1
            typical = median(peer_spend)
            bottom, *_, top = quantiles(peer_spend, n=10, method="inclusive")
            result = (spend - typical, record, income, kids, teens, spend, typical, len(peer_spend))
            if spend > top:
                higher.append(result)
            elif spend < bottom:
                lower.append(result)

    print("\nWho spent far more or less than similar households?")
    print("  For each customer, we used up to 30 households with the closest incomes")
    print("  within 20% and the same numbers of children and teens at home.")
    print("  Each comparison uses at least 10 other households. We set aside records\n"
          "  flagged for review and those missing income, household counts or spending.")
    print(f"  Compared {compared:,} of {len(source.rows):,} customers after screening.")
    print("  Below are the five biggest gaps from typical peer spending in each")
    print("  direction, among customers above or below their peers' middle 80%.")
    for title, results in (("Spent much more", higher), ("Spent much less", lower)):
        print(f"  {title}")
        if not results:
            print("    No qualifying records.")
        for gap, record, income, kids, teens, spend, typical, count in sorted(
            results, key=lambda result: (-abs(result[0]), result[1])
        )[:5]:
            print(f"    Record {record:,} — spent {spend:,g} vs. {typical:,g} typical "
                  f"({gap:+,g}) across {count} peers. Income {income:,g}, "
                  f"{kids:g} children and {teens:g} teens at home.")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    print("Record numbers count customer rows from 1, excluding the CSV header.\n")
    compare_spending(source, flag_records(source))


if __name__ == "__main__":
    main()
