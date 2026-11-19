"""Flag questionable records and compare spending with similar households."""

from collections import defaultdict
from heapq import nsmallest
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import NEIGHBORS, fit


PROFILE = ("INCOME", "KIDHOME", "TEENHOME")
SPEND = "MNTTOTAL"
MIN_PEERS = 10
INCOME_WINDOW = 0.20


def check_records(names, records):
    income = names.index("INCOME")
    spending = [(i, name) for i, name in enumerate(names)
                if name.startswith("MNT") and not name.endswith("X")]
    incomes = sorted((row[income], record) for record, row in records
                     if row[income] != "?")
    flags = defaultdict(list)

    print("\nWhich customer records should we check for typos?")
    if len(incomes) >= 2:
        low, _, high = quantiles([value for value, _ in incomes], method="inclusive")
        margin = 1.5 * (high - low)
        lower, upper = max(0, low - margin), high + margin
        for value, record in incomes:
            if value <= 0 or value < lower or value > upper:
                flags[record].append(f"unusual income of {value:,}")
        count = len(flags)
        print(f"  {count:,} incomes flagged. The income check uses the middle half of "
              f"reported incomes to set review bounds of {lower:,.0f} to {upper:,.0f}, "
              "and also flags zero income.")
        for label, (value, record) in zip(("Lowest", "Highest"), (incomes[0], incomes[-1])):
            print(f"  {label} reported income was {value:,} (record {record:,}).")

    negative = 0
    for record, row in records:
        amounts = [(name, row[i]) for i, name in spending if row[i] != "?" and row[i] < 0]
        if amounts:
            negative += 1
            flags[record].extend(
                f"{'regular-product spending' if name == 'MNTREGULARPRODS' else name} of {value:,}"
                for name, value in amounts
            )
    print(f"  {negative:,} records have negative spending. Check flagged values against the source.")
    for record, reasons in sorted(flags.items()):
        print(f"    Record {record:,} has {', '.join(reasons)}.")
    return flags


def compare_spending(names, records, flags):
    columns = [names.index(name) for name in (*PROFILE, SPEND)]
    usable = [(record, row) for record, row in records
              if record not in flags and all(row[i] != "?" for i in columns)]
    # Spending is kept in the projected rows but excluded from the distance.
    model = fit([*PROFILE, "SpendX"],
                ([row[i] for i in columns] for _, row in usable),
                PROFILE, ("SpendX",))
    households = defaultdict(list)
    for (record, _), profile in zip(usable, model.rows):
        households[tuple(profile[1:3])].append((record, profile))

    gaps = []
    for household in households.values():
        for record, profile in household:
            income, kids, teens, spent = profile
            peers = nsmallest(
                NEIGHBORS,
                ((other, row) for other, row in household
                 if other != record and abs(row[0] - income) <= INCOME_WINDOW * income),
                key=lambda pair: (ezr.xdist(model, profile, pair[1]), pair[0]),
            )
            if len(peers) >= MIN_PEERS:
                typical = median(row[3] for _, row in peers)
                gaps.append((spent - typical, record, spent, typical, income, kids, teens))

    print("\nWho spends much more or less than similar households?")
    print(f"  Compared {len(gaps):,} of {len(usable):,} usable records. Each comparison "
          f"uses the median spending of {MIN_PEERS} to {NEIGHBORS} other customers "
          f"with the same numbers of children and teens at home and income within {INCOME_WINDOW:.0%}.")
    print("  Spending uses the file's total-spending field. Flagged records and records "
          "with missing comparison values are left out.")
    for label, direction in (("More than peers", 1), ("Less than peers", -1)):
        print(f"  {label} (up to five largest gaps in spending)")
        ranked = nsmallest(5, (entry for entry in gaps if direction * entry[0] > 0),
                           key=lambda entry: (-direction * entry[0], entry[1]))
        if not ranked:
            print("    No records in this group.")
        for gap, record, spent, typical, income, kids, teens in ranked:
            print(f"    Record {record:,} spent {spent:,} vs. a peer median of {typical:,} "
                  f"({gap:+,}). Income {income:,}, children {kids}, teens {teens}.")


def main():
    source = ezr.csv("data/Marketing_Analytics.csv")
    names = next(source)
    records = list(enumerate(source, start=1))
    print("Record 1 is the first customer row after the CSV header.")
    flags = check_records(names, records)
    compare_spending(names, records, flags)


if __name__ == "__main__":
    main()
