"""Flag suspect customer records and unusual spending among similar households."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import PROFILE, fit


def flag_records(names, rows):
    income = names.index("INCOME")
    spending = [(i, name) for i, name in enumerate(names)
                if name.startswith("MNT") and not name.endswith("X")]
    incomes = sorted((row[income], number)
                     for number, row in enumerate(rows, 1)
                     if row[income] != "?")
    tail_size = (len(incomes) + 199) // 200
    flags = defaultdict(list)
    for label, tail in (("low", incomes[:tail_size]),
                        ("high", incomes[len(incomes) - tail_size:])):
        for value, number in tail:
            flags[number].append(f"unusually {label} income ({value:,})")
    for number, row in enumerate(rows, 1):
        for i, name in spending:
            if row[i] != "?" and row[i] < 0:
                label = {"MNTREGULARPRODS": "regular-product spending",
                         "MNTTOTAL": "total spending"}.get(name, name)
                flags[number].append(f"negative {label} ({row[i]:,})")
    return flags


def spending_gaps(table, flags):
    households = defaultdict(list)
    for number, profile in enumerate(table.rows, 1):
        if number not in flags and "?" not in profile:
            income, kids, teens, spend = profile
            households[kids, teens].append((number, income, spend))

    for group in households.values():
        if len(group) < 11:
            continue
        for number, income, spend in group:
            peers = sorted((abs(other_income - income), other_number, other_spend)
                           for other_number, other_income, other_spend in group
                           if other_number != number)[:25]
            typical = median(other_spend for _, _, other_spend in peers)
            yield spend - typical, number, income, spend, typical


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    names = next(source)
    rows = list(source)
    flags = flag_records(names, rows)

    print("Customer row numbers start at 1 after the header.")
    print(f"\nWhich records should we check? {len(flags):,} flagged out of {len(rows):,}.")
    print("Review negative spending and the lowest and highest 0.5% of recorded "
          "incomes (rounded up). Extreme incomes may be genuine.")
    for number, reasons in sorted(flags.items()):
        print(f"  Row {number:,} — {', '.join(reasons)}")

    table = fit(names, rows, PROFILE[1:], ("MNTTOTAL",))
    gaps = sorted(spending_gaps(table, flags))
    print("\nWho spends much more or less than similar households?")
    print("For each customer, compare recorded total spending with the median of "
          "up to 25 other customers with the same numbers of children and teens at "
          "home and the closest incomes.")
    print(f"Compared {len(gaps):,} customers. Comparisons require complete records, "
          "no flags above, and at least 10 eligible peers.")
    for label, results in (
        ("Most above typical spending", [g for g in reversed(gaps) if g[0] > 0][:5]),
        ("Most below typical spending", [g for g in gaps if g[0] < 0][:5]),
    ):
        print(f"\n{label}")
        if not results:
            print("  No matches.")
        for gap, number, income, spend, typical in results:
            print(f"  Row {number:,} — income {income:,}, spent {spend:,} vs. "
                  f"{typical:,} typical ({gap:+,}).")


if __name__ == "__main__":
    main()
