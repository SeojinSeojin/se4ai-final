"""Flag questionable customer data and compare spending with similar households."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FAMILY = ("KIDHOME", "TEENHOME")
SPEND = "MNTTOTAL"
PEER_LIMIT = 25
MIN_PEERS = 8
INCOME_TOLERANCE = 0.15
DISPLAY_LIMIT = 10


def read_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        header = next(reader)
        columns = [
            (index, name.rstrip("+-"), name[0].isupper())
            for index, name in enumerate(header)
            if not name.endswith("X")
        ]
        for fields in reader:
            values = {}
            for index, name, numeric in columns:
                value = fields[index].strip()
                if value == "?":
                    values[name] = None
                elif numeric:
                    try:
                        number = float(value)
                        values[name] = number if math.isfinite(number) else value
                    except ValueError:
                        values[name] = value
                else:
                    values[name] = value
            yield reader.line_num, values


def fences(values, width):
    lower, _, upper = quantiles(values, n=4, method="inclusive")
    spread = upper - lower
    return lower - width * spread, upper + width * spread


def audit(customers):
    incomes = [
        row["INCOME"] for _, row in customers
        if isinstance(row["INCOME"], float) and row["INCOME"] > 0
    ]
    # Use both the original and proportional scales to catch unusual tails.
    _, high = fences(incomes, 1.5)
    log_low, _ = fences([math.log(income) for income in incomes], 2.5)
    low = math.exp(log_low)
    flagged = {}
    for line, row in customers:
        issues = []
        for name, value in row.items():
            if name[0].isupper() and isinstance(value, str):
                issues.append(f"{name} has an invalid number ({value!r})")
            elif name.startswith("MNT") and value is not None and isinstance(value, float) and value < 0:
                issues.append(f"negative spending in {name} ({value:,.0f})")

        income = row["INCOME"]
        if isinstance(income, float):
            if income <= 0:
                issues.append(f"nonpositive income ({income:,.0f})")
            elif income < low or income > high:
                issues.append(f"unusual income ({income:,.0f})")
        for field in FAMILY:
            count = row[field]
            if isinstance(count, float) and (count < 0 or not count.is_integer()):
                issues.append(f"invalid household count in {field} ({count:g})")
        if issues:
            flagged[line] = issues
    return flagged, low, high


def compare_spending(customers, flagged):
    groups = defaultdict(list)
    missing = 0
    for line, row in customers:
        if line in flagged:
            continue
        if any(row[field] is None for field in ("INCOME", *FAMILY, SPEND)):
            missing += 1
            continue
        groups[tuple(row[field] for field in FAMILY)].append((line, row))

    higher, lower = [], []
    sparse = compared = 0
    for group in groups.values():
        for line, row in group:
            income = row["INCOME"]
            neighbors = sorted(
                (abs(peer["INCOME"] - income), peer_line, peer[SPEND])
                for peer_line, peer in group
                if peer_line != line
                and abs(peer["INCOME"] - income) <= income * INCOME_TOLERANCE
            )[:PEER_LIMIT]
            if len(neighbors) < MIN_PEERS:
                sparse += 1
                continue
            compared += 1
            peer_spend = [spend for _, _, spend in neighbors]
            typical = median(peer_spend)
            low, high = fences(peer_spend, 1.5)
            actual = row[SPEND]
            result = (abs(actual - typical), line, row, typical, len(neighbors))
            if actual > high and actual >= 2 * typical:
                higher.append(result)
            elif actual < low and actual <= typical / 2:
                lower.append(result)
    return higher, lower, compared, sparse, missing


def show_outliers(label, results):
    print(f"\n{label} ({len(results)} customers)")
    if not results:
        print("  None met the comparison rule.")
        return
    if len(results) > DISPLAY_LIMIT:
        print(f"  Showing the {DISPLAY_LIMIT} largest spending gaps.")
    ranked = sorted(
        results, key=lambda result: (-result[0], result[1])
    )
    for gap, line, row, typical, count in ranked[:DISPLAY_LIMIT]:
        kids, teens = (row[field] for field in FAMILY)
        print(
            f"  Line {line:,} | income {row['INCOME']:,.0f} | "
            f"kids {kids:g}, teens {teens:g} | spent {row[SPEND]:,.0f} | "
            f"peer median {typical:,.1f} ({count} peers) | gap {gap:,.1f}"
        )
    remaining = sorted(line for _, line, _, _, _ in ranked[DISPLAY_LIMIT:])
    if remaining:
        print("  Other matching CSV lines (spaces separate line numbers)")
        for start in range(0, len(remaining), 16):
            print("   ", " ".join(str(line) for line in remaining[start:start + 16]))


def main():
    customers = list(read_customers(DATA))
    flagged, low, high = audit(customers)
    print(f"Customer spending review | {len(customers):,} records")
    print("Line numbers refer to the CSV, with the header on line 1.")
    print(f"\n1. Possible data errors ({len(flagged)} records to check)")
    print(f"  Income review cutoffs from this file are {low:,.0f} and {high:,.0f}.")
    print("  Verify unusual amounts against the source before correcting them.")
    for line, issues in flagged.items():
        print(f"  Line {line:,} | " + ", ".join(issues))
    if not flagged:
        print("  No records triggered the checks.")

    higher, lower, compared, sparse, missing = compare_spending(customers, flagged)
    print("\n2. Customers who spend much more or less than similar households")
    print(
        "  Spending is the recorded total (MNTTOTAL), which excludes gold products.\n"
        f"  Peers have the same numbers of kids and teens and income within "
        f"{INCOME_TOLERANCE:.0%}.\n"
        f"  Each comparison uses the closest {PEER_LIMIT} available peers by income "
        f"and requires at least {MIN_PEERS}.\n"
        "  A customer must spend at least twice or at most half the peer median "
        "and fall outside\n"
        "  the peer spending range defined by the quartiles plus 1.5 times "
        "their spread on either side."
    )
    print(
        f"  Compared {compared:,} customers. Skipped {len(flagged)} flagged records, "
        f"{missing} with missing inputs,\n  and {sparse} with too few nearby peers."
    )
    show_outliers("Much higher spending", higher)
    show_outliers("Much lower spending", lower)
    print("\nThese comparisons describe past spending. Campaign response and retention need separate evidence.")


if __name__ == "__main__":
    main()
