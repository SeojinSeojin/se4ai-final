"""Review questionable records and spending relative to similar households."""

from collections import defaultdict
from math import isfinite
from statistics import median, quantiles

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import NEIGHBORS, similar_customers

INCOME = "INCOME"
FAMILY = ("KIDHOME", "TEENHOME")
SPEND = "MNTTOTAL"
MIN_PEERS = 10


def usable(value):
    return value is not None and isfinite(value)


def review_records(customers):
    incomes = [row[INCOME] for _, row in customers
               if usable(row[INCOME]) and row[INCOME] > 0]
    lower, _, upper = (quantiles(incomes, method="inclusive") if len(incomes) >= 2
                       else (0, 0, 0))
    spread = upper - lower
    low, high = lower - 3 * spread, upper + 3 * spread
    print("\nRecords to verify for possible data errors")
    print(f"Income check flags nonpositive values and values far outside the usual range "
          f"(below {max(0, low):,.0f} or above {high:,.0f}). Spending should be nonnegative.")
    clean = []
    unusual_incomes = 0
    for line, row in customers:
        reasons = []
        income = row[INCOME]
        if income is not None and (not usable(income) or income <= 0 or
                                   (len(incomes) >= 2 and (income < low or income > high))):
            reasons.append(f"unusual income ({income:,.0f})")
            unusual_incomes += 1
        for name, value in row.items():
            if name.startswith("MNT") and value is not None:
                if not usable(value):
                    reasons.append(f"invalid spending in {name} ({value})")
                elif value < 0:
                    label = {"MNTREGULARPRODS": "regular-product spending",
                             SPEND: "total spending"}.get(name, name)
                    reasons.append(f"negative {label} ({value:,.0f})")
        if reasons:
            print(f"  CSV line {line:,} — {', '.join(reasons)}")
        else:
            clean.append((line, row))
    print(f"{len(customers) - len(clean):,} records to verify out of {len(customers):,}.")
    print(f"Unusual incomes flagged: {unusual_incomes:,}.")
    return clean


def compare_spending(customers):
    households = defaultdict(list)
    for line, row in customers:
        if all(usable(row[name]) for name in (INCOME, SPEND, *FAMILY)):
            households[tuple(row[name] for name in FAMILY)].append((line, row))

    above, below = [], []
    compared = 0
    for group in households.values():
        for line, row in group:
            income = row[INCOME]
            candidates = [peer for peer_line, peer in group if peer_line != line
                          and abs(peer[INCOME] - income) <= 0.20 * income]
            peers = similar_customers(row, candidates, (INCOME,), (SPEND,))
            # The shared matcher has no distance scale when all incomes tie.
            if not peers:
                peers = candidates[:NEIGHBORS]
            if len(peers) < MIN_PEERS:
                continue
            compared += 1
            amounts = [peer[SPEND] for peer in peers]
            typical = median(amounts)
            low, *_, high = quantiles(amounts, n=10, method="inclusive")
            gap = row[SPEND] - typical
            if abs(gap) > typical / 2:
                result = (abs(gap), line, row, typical, len(peers))
                if row[SPEND] > high:
                    above.append(result)
                elif row[SPEND] < low:
                    below.append(result)

    print("\nCustomers who spent far more or far less than similar households")
    print(f"Compared {compared:,} shoppers using {MIN_PEERS} to {NEIGHBORS} other shoppers "
          "with the same numbers of children and teens at home and incomes within 20%.")
    print(f"Skipped {len(customers) - compared:,} shoppers among the records that passed review "
          "because they had missing data or too few peers.")
    print("A shopper is flagged if total spending falls outside the middle 80% of peer spending "
          "and differs from the peer median by more than half of that median.")
    for label, matches in (("Spent far more", above), ("Spent far less", below)):
        print(f"\n{label} — {len(matches):,} shoppers. Showing up to five largest gaps.")
        for gap, line, row, typical, count in sorted(matches, reverse=True)[:5]:
            print(f"  CSV line {line:,} — spent {row[SPEND]:,.0f} vs. typical {typical:,.0f} "
                  f"({gap:,.0f} difference, {count} peers). Income {row[INCOME]:,.0f}, "
                  f"{row['KIDHOME']:g} children and {row['TEENHOME']:g} teens at home.")


def main():
    print("Customer spending review. Record locations use CSV line numbers, with the header on line 1.")
    compare_spending(review_records(list(load_customers())))


if __name__ == "__main__":
    main()
