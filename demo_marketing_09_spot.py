"""Flag questionable customer records and unusual spending for Sam."""

from collections import defaultdict
from statistics import median

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import nearest_customers


INCOME = "INCOME"
FAMILY = ("KIDHOME", "TEENHOME")
SPEND = "MNTTOTAL"
SPEND_LABELS = {
    "MNTWINES": "wine spending",
    "MNTFRUITS": "fruit spending",
    "MNTMEATPRODUCTS": "meat spending",
    "MNTFISHPRODUCTS": "fish spending",
    "MNTSWEETPRODUCTS": "sweets spending",
    "MNTGOLDPRODS": "gold product spending",
    SPEND: "total spending",
    "MNTREGULARPRODS": "regular product spending",
}


def data_issues(row):
    income = row[INCOME]
    if income is not None and not 10_000 <= income <= 100_000:
        yield f"unusual reported income ({income:,.0f})"
    for column, label in SPEND_LABELS.items():
        value = row[column]
        if value is not None and value < 0:
            yield f"negative {label} ({value:,.0f})"


def print_spending(groups):
    print("\n2. Who spends much more or less than similar customers?")
    print("Typical spending is the median for up to 25 other customers with the same")
    print("numbers of kids and teens at home and the closest reported incomes.")
    print("A large gap is at least 100 spending units, with spending at least twice")
    print("or at most half the peer median. The largest gaps appear first.")

    higher, lower = [], []
    compared = 0
    for family, group in groups.items():
        for line, row in group:
            peers = nearest_customers(
                [peer for peer_line, peer in group if peer_line != line],
                row, (INCOME,), SPEND,
            )
            if not peers:
                continue
            compared += 1
            actual = row[SPEND]
            typical = median(peer[SPEND] for peer in peers)
            gap = actual - typical
            result = (abs(gap), line, row[INCOME], family, actual, typical, gap, len(peers))
            if gap >= 100 and actual >= 2 * typical:
                higher.append(result)
            elif gap <= -100 and actual <= typical / 2:
                lower.append(result)

    print(f"Compared {compared:,} customers with complete, unflagged records and peers.")
    for label, matches in (("Much more", higher), ("Much less", lower)):
        print(f"\n{label} | {len(matches):,} customers (showing up to 10)")
        for _, line, income, (kids, teens), actual, typical, gap, count in sorted(
            matches, key=lambda result: (-result[0], result[1])
        )[:10]:
            print(f"  Line {line:>4} | income {income:,.0f} | kids {kids:g}, teens {teens:g}"
                  f" | spent {actual:,.0f} vs. {typical:,.1f} typical ({gap:+,.1f})"
                  f" | {count} peers")


def main():
    customers = list(read_customers())
    print(f"Checked {len(customers):,} customer records. Line numbers include the CSV header.")
    print("\n1. Which records should we check for possible data errors?")
    print("Review incomes below 10,000 or above 100,000 and any negative spending.")
    print("Unusual incomes can be genuine. Verify flagged values against the source.")
    groups = defaultdict(list)
    flagged = 0
    for line, row in customers:
        issues = list(data_issues(row))
        if issues:
            flagged += 1
            print(f"  Line {line:>4} | " + ", ".join(issues))
        elif all(row[column] is not None for column in (INCOME, *FAMILY, SPEND)):
            groups[tuple(row[column] for column in FAMILY)].append((line, row))
    print(f"{flagged:,} records to review.")
    print_spending(groups)


if __name__ == "__main__":
    main()
