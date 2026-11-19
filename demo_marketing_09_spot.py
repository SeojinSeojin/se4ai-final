"""Flag questionable records and unusually high or low merchandise spending."""

from collections import defaultdict
from math import exp, isfinite, log
from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"


def is_number(value):
    return isinstance(value, (int, float)) and isfinite(value)


def income_bounds(incomes):
    """Use a proportional lower fence and a raw upper fence."""
    low, high = quantiles(incomes, n=4)[::2]
    log_low, log_high = quantiles([log(value) for value in incomes], n=4)[::2]

    return exp(log_low - 1.5 * (log_high - log_low)), high + 1.5 * (high - low)


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    columns = {name.rstrip("+-"): i for i, name in enumerate(names)
               if name[0].isupper() and not name.endswith("X")}
    spending_columns = [name for name in columns if name.startswith("MNT")]
    incomes = []
    records = []
    for number, row in enumerate(source, start=1):
        values = {name: row[i] for name, i in columns.items()}
        income = values["INCOME"]
        if is_number(income) and income > 0:
            incomes.append(income)
        records.append((number, values))

    lower, upper = income_bounds(incomes)
    flags = []
    households = defaultdict(list)
    for number, values in records:
        income = values["INCOME"]
        family = values["KIDHOME"], values["TEENHOME"]
        total = values["MNTTOTAL"]
        reasons = []
        if not is_number(income) or income <= 0:
            reasons.append(f"missing or invalid income ({income})")
        elif not lower <= income <= upper:
            reasons.append(f"unusual income ({income:,.0f})")
        for name in spending_columns:
            value = values[name]
            if is_number(value) and value < 0:
                label = {"MNTREGULARPRODS": "regular-product spending",
                         "MNTTOTAL": "total spending"}.get(name, name)
                reasons.append(f"negative {label} ({value:,.0f})")
        if not is_number(total):
            reasons.append("missing or invalid total spending")
        if any(not is_number(count) or count < 0 or count % 1 for count in family):
            reasons.append("missing or invalid child or teen count")

        if reasons:
            flags.append((number, "; ".join(reasons)))
        else:
            households[family].append((number, income, total))

    print(f"Records to verify before using the mailing list ({len(flags)} of {len(records):,})")
    print("Record numbers start at 1 after the CSV header. Amounts are in the file's units.")
    print(f"Income review range from this file: {lower:,.0f} to {upper:,.0f}.")
    for number, reason in flags:
        print(f"  Record {number:,}: {reason}")
    if not flags:
        print("  No records met the review rules.")
    print("Check flagged values against the source. Unusual income alone may be genuine.")

    higher, lower_spending = [], []
    compared = 0
    for family, customers in households.items():
        for number, income, total in customers:
            peers = sorted(
                (abs(other_income - income), other_number, spending)
                for other_number, other_income, spending in customers
                if other_number != number and abs(other_income - income) <= 0.25 * income
            )[:25]
            if len(peers) < 12:
                continue
            compared += 1
            amounts = [spending for _, _, spending in peers]
            typical = median(amounts)
            # Compare proportional gaps while allowing zero spending.
            logs = [log(1 + value) for value in amounts]
            center = median(logs)
            spread = 1.4826 * median(abs(value - center) for value in logs)
            gap = log(1 + total) - center
            if abs(gap) >= max(log(2), 3 * spread):
                group = higher if gap > 0 else lower_spending
                group.append((abs(gap), number, income, family, total, typical, len(peers)))

    print("\nCustomers who spend much more or less than similar households")
    print("Compared with up to 25 other records with the same child and teen counts")
    print("and the closest incomes within 25%. Each comparison needed at least 12 peers.")
    print("A flag requires roughly double or half typical spending and a gap large")
    print("relative to how much those peers' spending varies.")
    print(f"Compared {compared:,} records. "
          f"{len(records) - len(flags) - compared:,} had too few peers, "
          f"and {len(flags)} needed verification.")
    for label, group in (("Higher spending", higher), ("Lower spending", lower_spending)):
        print(f"\n{label} ({len(group):,} flagged, largest proportional gaps first)")
        if not group:
            print("  No records met the spending rule.")
        for _, number, income, (kids, teens), total, typical, count in sorted(group, reverse=True):
            print(f"  Record {number:,}: spent {total:,.0f} vs. typical {typical:,.1f} "
                  f"among {count} peers | income {income:,.0f}, children {kids}, teens {teens}")


if __name__ == "__main__":
    main()
