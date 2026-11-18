"""Flag questionable records and compare spending with similar households."""

from collections import defaultdict
from statistics import median, quantiles

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import NEIGHBORS, SIGNUP, nearest_customers


INCOME, *FAMILY = SIGNUP[1:]
SPEND = "MNTTOTAL"


def screen(customers):
    incomes = [row[INCOME] for _, row in customers
               if row[INCOME] is not None and row[INCOME] > 0]
    lower, _, upper = quantiles(incomes, method="inclusive")
    spread = upper - lower
    low, high = lower - spread, upper + spread
    print("1. Records to check for possible data errors")
    print(f"Income review range is {low:,.0f} to {high:,.0f}, based on the middle "
          "half of reported incomes, extended by its width on each side.")
    clean = []
    for line, row in customers:
        issues = []
        income = row[INCOME]
        if income is not None and (income <= 0 or not low <= income <= high):
            issues.append(f"unusual income of {income:,.0f}")
        for name, amount in row.items():
            if name.startswith("MNT") and amount is not None and amount < 0:
                label = "regular-product spending" if name == "MNTREGULARPRODS" else name
                issues.append(f"negative {label} ({amount:,.0f})")
        if issues:
            print(f"  CSV line {line} — " + ", ".join(issues))
        else:
            clean.append((line, row))
    print(f"{len(customers) - len(clean):,} records to verify against the source.")
    return clean


def compare_spending(customers):
    households = defaultdict(list)
    for line, row in customers:
        if all(row[name] is not None for name in (INCOME, *FAMILY, SPEND)):
            households[tuple(row[name] for name in FAMILY)].append((line, row))

    print("\n2. Who spends much more or less than similar households?")
    print(f"Compare food and wine spending with up to {NEIGHBORS} other customers "
          "who have the same numbers of children and teens at home and income "
          "within 20%. Records flagged above are excluded.")
    print("A customer needs at least 10 peers. The lists show the five biggest "
          "gaps from the peer median in each direction among customers outside "
          "their peers' middle 80% of spending.")
    higher, lower = [], []
    compared = 0
    for group in households.values():
        for line, row in group:
            income = row[INCOME]
            candidates = [
                (other_line, other) for other_line, other in group
                if other_line != line and abs(other[INCOME] - income) <= 0.2 * income
            ]
            if len(candidates) < 10:
                continue
            peers = nearest_customers(row, candidates, (INCOME,), (SPEND,))
            amounts = [other[SPEND] for _, other in peers]
            deciles = quantiles(amounts, n=10, method="inclusive")
            typical = median(amounts)
            spent = row[SPEND]
            compared += 1
            result = (abs(spent - typical), line, row, typical, len(peers))
            if spent > deciles[-1]:
                higher.append(result)
            elif spent < deciles[0]:
                lower.append(result)

    print(f"Compared {compared:,} of {len(customers):,} records that passed review.")
    for title, results in (("Spent more", higher), ("Spent less", lower)):
        print(f"\n{title} ({len(results):,} outside the peer range)")
        for gap, line, row, typical, count in sorted(results, reverse=True)[:5]:
            kids, teens = (row[name] for name in FAMILY)
            print(f"  CSV line {line} — spent {row[SPEND]:,.0f} vs. peer median "
                  f"{typical:,.1f} (gap {gap:,.1f}), income {row[INCOME]:,.0f}, "
                  f"children at home {kids:g}, teens at home {teens:g}, {count} peers")


def main():
    print("CSV line numbers include the header. Amounts use the CSV's units.\n")
    compare_spending(screen(read_customers()))


if __name__ == "__main__":
    main()
