"""Screen marketing records and compare spending among similar households."""

from collections import defaultdict
from math import exp, isfinite, log
from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
MAX_PEERS = 30
MIN_PEERS = 10
INCOME_TOLERANCE = 0.20


def number(value):
    return type(value) in (int, float) and isfinite(value)


def income_limits(records, income_at):
    incomes = [log(row[income_at]) for _, row in records
               if number(row[income_at]) and row[income_at] > 0]
    if len(incomes) < 4:
        return None
    low, _, high = quantiles(incomes, n=4, method="inclusive")
    margin = 1.5 * (high - low)
    return exp(low - margin), exp(high + margin)


def review_record(row, income_col, spending_cols, family_cols, limits):
    issues = []
    for col in [income_col, *family_cols, *spending_cols]:
        value = row[col.at]
        if value == "?":
            issues.append(f"{col.txt} is missing")
        elif not number(value):
            issues.append(f"{col.txt} has an invalid value ({value!r})")
        elif col is income_col:
            if value <= 0:
                issues.append(f"Income is nonpositive ({value:,.0f})")
            elif limits and not limits[0] <= value <= limits[1]:
                direction = "low" if value < limits[0] else "high"
                issues.append(f"Unusually {direction} income ({value:,.0f})")
        elif value < 0 or (col in family_cols and value != int(value)):
            label = {
                "KIDHOME": "Children at home",
                "TEENHOME": "Teens at home",
                "MNTREGULARPRODS": "Regular-product spending",
                "MNTTOTAL": "Total spending",
            }.get(col.txt, col.txt)
            issues.append(f"{label} has an unexpected value ({value:,.2f})")
    return issues


def compare(households):
    high, low = [], []
    compared = 0
    for family, group in households.items():
        for line, income, spend in group:
            candidates = [
                (abs(other_income - income), other_line, other_spend)
                for other_line, other_income, other_spend in group
                if other_line != line
                and abs(other_income - income) <= INCOME_TOLERANCE * income
            ]
            peers = [amount for _, _, amount in sorted(candidates)[:MAX_PEERS]]
            if len(peers) < MIN_PEERS:
                continue
            compared += 1
            typical = median(peers)
            percentiles = quantiles(peers, n=20, method="inclusive")
            result = (line, income, family, spend, typical, len(peers))
            if spend > percentiles[-1] and spend >= 2 * typical:
                high.append(result)
            elif spend < percentiles[0] and spend <= typical / 2:
                low.append(result)
    return compared, high, low


def print_findings(title, findings, direction):
    print(f"\n{title} ({len(findings)} records)")
    if not findings:
        print("  None met both thresholds.")
        return
    findings.sort(key=lambda item: (-direction * (item[3] - item[4]), item[0]))
    for line, income, (kids, teens), spend, typical, count in findings:
        print(f"  Row {line:>4} | income {income:>7,.0f} | {kids:.0f} children, "
              f"{teens:.0f} teens | spent {spend:>7,.0f} vs "
              f"{typical:>7,.0f} typical ({count} peers)")


def main():
    source = ezr.csv(str(DATA))
    schema = ezr.Tbl([next(source)])
    records = list(enumerate(source, start=2))
    columns = {col.txt.rstrip("+-"): col for col in schema.cols.values()
               if isinstance(col, ezr.Num)}
    income_col = columns["INCOME"]
    family_cols = [columns[name] for name in ("KIDHOME", "TEENHOME")]
    spending_cols = [col for name, col in columns.items() if name.startswith("MNT")]
    total_at = columns["MNTTOTAL"].at
    limits = income_limits(records, income_col.at)

    print(f"Reviewed {len(records):,} customer records. Row numbers refer to "
          "the CSV, with the header on row 1.")
    print("\n1. Which records should we check for possible data errors?")
    if limits:
        print(f"  The income screen flags values outside {limits[0]:,.0f} to "
              f"{limits[1]:,.0f}, based on the middle half of incomes on a log scale.")
    print("  Unusual income can be genuine. Check flagged values against the source.")
    print("  A negative regular-product amount can also reflect how the field is "
          "calculated. Check the calculation as well as the source values.")

    households = defaultdict(list)
    flagged = 0
    for line, row in records:
        issues = review_record(row, income_col, spending_cols, family_cols, limits)
        if issues:
            print(f"  Row {line:>4} | " + " | ".join(issues))
            flagged += 1
        else:
            family = tuple(row[col.at] for col in family_cols)
            households[family].append((line, row[income_col.at], row[total_at]))
    print(f"  {flagged:,} records flagged for review.")

    compared, high, low = compare(households)
    print("\n2. Who spends far more or less than similar households?")
    print("  Spending uses the file's total spending field (MNTTOTAL).")
    print("  Peers have the same numbers of children and teens at home, and income "
          "within 20%. We use up to 30 of the closest incomes and require at least 10.")
    print("  We flag spending outside the middle 90% of peers when it is also at "
          "least twice or at most half the peer median.")
    print(f"  Compared {compared:,} records. Skipped {flagged:,} for data review "
          f"and {len(records) - flagged - compared:,} with too few peers.")
    print_findings("Spends much more", high, 1)
    print_findings("Spends much less", low, -1)


if __name__ == "__main__":
    main()
