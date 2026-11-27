"""Flag records for review and compare customer spending with similar households."""

from collections import defaultdict
from statistics import median

from demo_marketing_01_remember import percentile, read_customers
from demo_marketing_02_guess import similar_customers


FAMILY = ("KIDHOME", "TEENHOME")
PEER_COUNT = 20
INCOME_TAIL = 0.0025


def flag_records(customers):
    incomes = sorted(row["INCOME"] for row in customers if row["INCOME"] is not None)
    flagged = set()
    print("\nWhich records should we check for possible data errors?")
    print("  Review the lowest and highest 0.25% of recorded incomes and any negative spending.")
    print("  Unusual incomes can be genuine. Check the source before changing a value.")
    for row in customers:
        reasons = []
        income = row["INCOME"]
        if income is not None:
            rank = percentile(income, incomes)
            if income <= 0 or rank <= INCOME_TAIL or rank >= 1 - INCOME_TAIL:
                reasons.append(f"unusual income ({income:,.0f})")
        for field, value in row.items():
            if field.startswith("MNT") and value is not None and value < 0:
                label = "regular-product spending" if field == "MNTREGULARPRODS" else field
                reasons.append(f"negative {label} ({value:,.0f})")
        if reasons:
            flagged.add(row["record"])
            print(f"  Record {row['record']:,} — " + ", ".join(reasons))
    print(f"  {len(flagged):,} records flagged for review.")
    return flagged


def show_spending_gaps(customers, flagged):
    households = defaultdict(list)
    for row in customers:
        family = tuple(row[field] for field in FAMILY)
        if row["record"] not in flagged and None not in (*family, row["INCOME"], row["MNTTOTAL"]):
            households[family].append(row)

    gaps = []
    for group in households.values():
        matches = similar_customers(group, group, ("INCOME",), PEER_COUNT + 1)
        for row, closest in zip(group, matches):
            peers = [peer for peer in closest if peer is not row][:PEER_COUNT]
            if peers:
                typical = median(peer["MNTTOTAL"] for peer in peers)
                gaps.append((row["MNTTOTAL"] - typical, row, typical, peers))

    print("\nWho spends much more or less than similar households?")
    print("  Spending is the recorded total for wine, fruit, meat, fish and sweets.")
    print("  We compare each shopper with up to 20 other shoppers with the same numbers")
    print("  of kids and teens at home and the closest incomes. We skip flagged records")
    print("  and records missing income, household counts or spending.")
    print(f"  Compared {len(gaps):,} shoppers. The largest gaps are shown below.")
    for heading, direction in (("Spends more", 1), ("Spends less", -1)):
        print(f"  {heading}")
        ranked = sorted(gaps, key=lambda entry: direction * entry[0], reverse=True)
        for gap, row, typical, peers in ranked[:5]:
            if direction * gap > 0:
                incomes = [peer["INCOME"] for peer in peers]
                print(
                    f"    Record {row['record']:,} — spent {row['MNTTOTAL']:,.0f} vs "
                    f"{typical:,.1f} typical for {len(peers)} peers ({gap:+,.1f}). "
                    f"Income {row['INCOME']:,.0f} (peers {min(incomes):,.0f}–{max(incomes):,.0f})."
                )


def main():
    customers = list(read_customers())
    print(f"Reviewed {len(customers):,} customer records. Record 1 is the first row after the header.")
    flagged = flag_records(customers)
    show_spending_gaps(customers, flagged)


if __name__ == "__main__":
    main()
