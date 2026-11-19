"""Flag records for review and compare spending with similar households."""

from collections import defaultdict
from statistics import median, quantiles

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import find_neighbors

FAMILY = ("KIDHOME", "TEENHOME")
TOTAL = "MNTTOTAL"
PEERS = 30


def review_reasons(row, low_income, high_income):
    income = row.get("INCOME")
    if income is None:
        yield "income is missing"
    elif income <= 0:
        yield f"nonpositive income ({income:,.0f})"
    elif income < low_income or income > high_income:
        yield f"unusually {'low' if income < low_income else 'high'} income ({income:,.0f})"

    for name, value in row.items():
        if name.startswith("MNT") and value < 0:
            label = "regular-product spending" if name == "MNTREGULARPRODS" else name
            yield f"negative {label} ({value:,.0f})"


def spending_gaps(households):
    for group in households.values():
        nearest = find_neighbors([row for _, row in group], ("INCOME",), PEERS + 1)
        for record, row in group:
            income = row["INCOME"]
            matches = [
                peer[TOTAL] for peer in nearest(row)
                if peer is not row and abs(peer["INCOME"] - income) <= 0.2 * income
            ][:PEERS]
            if len(matches) < 10:
                continue
            typical = median(matches)
            yield record, row, typical, len(matches)


def main():
    customers = list(load_customers())
    incomes = [row["INCOME"] for _, row in customers if row.get("INCOME", 0) > 0]
    percentiles = quantiles(incomes, n=100, method="inclusive")
    low_income, high_income = percentiles[0], percentiles[-1]
    households = defaultdict(list)
    flagged = 0

    print("Record numbers start at 1 below the CSV header.")
    print("\nRecords to check for possible data errors")
    print(f"Check incomes outside the middle 98% ({low_income:,.0f} to "
          f"{high_income:,.0f}) and any negative spending. Unusual incomes can be real.")
    for record, row in customers:
        reasons = list(review_reasons(row, low_income, high_income))
        if reasons:
            flagged += 1
            print(f"  Record {record} — " + ", ".join(reasons))
        elif all(name in row for name in (*FAMILY, TOTAL)):
            households[tuple(row[name] for name in FAMILY)].append((record, row))
    print(f"{flagged:,} records flagged for review.")
    print("The regular-product field subtracts gold-product spending from recorded total "
          "spending, so a negative result can come from that calculation.")

    gaps = list(spending_gaps(households))
    print("\nCustomers who spend far more or less than similar households")
    print("Compare recorded total spending with the median for up to 30 other customers "
          "with the same numbers of children and teens at home and income within 20%.")
    print(f"Compared {len(gaps):,} of {len(customers):,} records. "
          "Each comparison needs at least 10 peers with complete matching details. "
          "Records flagged for review are left out.")
    print("Show the 10 largest spending gaps in each direction among cases with a gap of "
          "at least 100 and spending at least twice or at most half the peer median.")

    for direction, title in ((1, "Spend far more"), (-1, "Spend far less")):
        cases = []
        for record, row, typical, count in gaps:
            spent = row[TOTAL]
            gap = direction * (spent - typical)
            if gap >= 100 and gap >= (typical if direction == 1 else typical / 2):
                cases.append((gap, record, row, typical, count))

        print(f"\n{title} ({len(cases):,} customers qualify)")
        for _, record, row, typical, count in sorted(
            cases, key=lambda case: (-case[0], case[1])
        )[:10]:
            print(f"  Record {record} — spent {row[TOTAL]:,.0f} vs. {typical:,.1f} "
                  f"typical across {count} peers. Income {row['INCOME']:,.0f}, "
                  f"{row['KIDHOME']:g} children and {row['TEENHOME']:g} teens at home.")


if __name__ == "__main__":
    main()
