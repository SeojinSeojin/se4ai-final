"""Review unusual records and compare spending with similar households."""

from collections import defaultdict
from math import exp, isfinite, log
from statistics import median

import ezr
from demo_marketing_01_remember import DATA


PROFILE = ("INCOME", "KIDHOME", "TEENHOME")
SPEND = "MNTTOTAL"


def number(value):
    return type(value) in (int, float) and isfinite(value)


def income_limits(incomes):
    """Use a robust spread on log incomes so low and high ratios count alike."""
    logs = [log(income) for income in incomes]
    if len(logs) < 3:
        return 0, float("inf")
    center = median(logs)
    spread = 1.4826 * median(abs(value - center) for value in logs)
    if not spread:
        return 0, float("inf")
    return exp(center - 3 * spread), exp(center + 3 * spread)


def review(rows, spending):
    low, high = income_limits(row["INCOME"] for _, row in rows
                              if number(row["INCOME"]) and row["INCOME"] > 0)
    print("Records to check for possible data errors")
    print(f"  Income outside {low:,.0f}–{high:,.0f} is unusual for this file.")
    print("  Unusual income may be genuine. Check negative amounts against the source.")
    clean = []
    flagged = 0
    for line, row in rows:
        income = row["INCOME"]
        issues = []
        if income != "?" and (not number(income) or income <= 0):
            issues.append(f"invalid income ({income})")
        elif number(income) and not low <= income <= high:
            issues.append(f"unusually {'low' if income < low else 'high'} income ({income:,g})")
        for field in spending:
            amount = row[field]
            if amount == "?":
                continue
            if not number(amount):
                issues.append(f"invalid amount in {field} ({amount})")
            elif amount < 0:
                label = "regular-product spending" if field == "MNTREGULARPRODS" else field
                issues.append(f"negative {label} ({amount:,g})")
        if issues:
            flagged += 1
            print(f"  CSV line {line:,} — " + ", ".join(issues))
        elif all(number(row[field]) for field in (*PROFILE, SPEND)):
            clean.append((line, *(row[field] for field in PROFILE), row[SPEND]))
    print(f"  {flagged:,} of {len(rows):,} records flagged for review.")
    return clean


def compare(customers):
    groups = defaultdict(list)
    for customer in customers:
        groups[customer[2:4]].append(customer)

    gaps = []
    for line, income, children, teens, spend in customers:
        peers = [peer for peer in groups[children, teens]
                 if peer[0] != line and abs(peer[1] - income) <= 0.20 * income]
        peers.sort(key=lambda peer: (abs(peer[1] - income), peer[0]))
        peers = peers[:20]
        if len(peers) >= 10:
            typical = median(peer[-1] for peer in peers)
            gaps.append((spend - typical, line, income, children, teens,
                         spend, typical, len(peers)))

    print("\nWho spent much more or less than similar customers?")
    print("  We use recorded total spending and compare each customer with up to 20")
    print("  others with the same numbers of children and teens at home and income")
    print("  within 20%. We choose the closest incomes and use their median spending.")
    print(f"  {len(gaps):,} customers had at least 10 matches. Flagged and incomplete")
    print(f"  records were excluded. {len(customers) - len(gaps):,} had too few matches.")
    for heading, direction in (("More", 1), ("Less", -1)):
        ranked = sorted((gap for gap in gaps if direction * gap[0] > 0),
                        key=lambda gap: (-direction * gap[0], gap[1]))
        print(f"\n{heading} than peers — up to 10 largest spending gaps")
        if not ranked:
            print("  No customers with a gap in this direction.")
            continue
        print(" CSV line    Income  Kids  Teens    Spent  Peer median       Gap  Peers")
        for gap, line, income, kids, teens, spend, typical, count in ranked[:10]:
            print(f" {line:>8,} {income:>9,.0f} {kids:>5,.0f} {teens:>6,.0f}"
                  f" {spend:>8,.0f} {typical:>12,.1f} {gap:>+9,.1f} {count:>6}")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    spending = [name for name in names if name.startswith("MNT") and not name.endswith("X")]
    rows = [(line, dict(zip(names, row))) for line, row in enumerate(source, start=2)]
    print("CSV line identifies the customer record. The header is line 1.\n")
    compare(review(rows, spending))


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
