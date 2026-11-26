"""Review suspect customer records and spending relative to similar households."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PRODUCTS = (
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS",
)
REQUIRED = ("INCOME", "KIDHOME", "TEENHOME", "MNTTOTAL")


def number(value):
    if value == "?":
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError
    return result


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        columns = [
            (index, name.rstrip("+-"), name[0].isupper())
            for index, field in enumerate(next(reader))
            if (name := field.strip()) and not name.endswith("X")
        ]
        for fields in reader:
            line = reader.line_num
            if not fields:
                continue
            values = {}
            problems = []
            for index, name, numeric in columns:
                raw = fields[index].strip() if index < len(fields) else "?"
                try:
                    values[name] = number(raw) if numeric else raw
                except ValueError:
                    problems.append(f"{name} has an invalid numeric value ({raw!r})")
            yield line, values, problems


def review(values, problems):
    income = values.get("INCOME")
    if income is not None and not 10_000 <= income <= 100_000:
        problems.append(f"unusual income ({income:,.0f})")

    for name, value in values.items():
        if name.startswith("MNT") and isinstance(value, (int, float)) and value < 0:
            problems.append(f"negative spending in {name} ({value:,.0f})")

    for name in ("KIDHOME", "TEENHOME"):
        count = values.get(name)
        if count is not None and (count < 0 or not count.is_integer()):
            problems.append(f"invalid household count in {name} ({count:g})")

    total = values.get("MNTTOTAL")
    amounts = [values.get(name) for name in PRODUCTS]
    if total is not None and all(amount is not None for amount in amounts):
        if not math.isclose(total, sum(amounts), rel_tol=0, abs_tol=0.01):
            problems.append("recorded total differs from the sum of the five product categories")


def compare_spending(households):
    higher, lower = [], []
    compared = 0
    for group in households.values():
        for line, income, kids, teens, spend in group:
            nearby = [
                (abs(other_income - income), other_line, other_spend)
                for other_line, other_income, _, _, other_spend in group
                if other_line != line and abs(other_income - income) <= 10_000
            ]
            peers = sorted(nearby)[:20]
            if len(peers) < 10:
                continue
            compared += 1
            typical = median(peer_spend for _, _, peer_spend in peers)
            gap = spend - typical
            if abs(gap) >= max(100, typical * 0.5):
                results = higher if gap > 0 else lower
                results.append((abs(gap), line, income, kids, teens, spend, typical, len(peers)))
    return compared, higher, lower


def print_examples(label, results):
    print(f"\n{label} ({len(results):,} customers, up to 10 largest gaps shown)")
    if not results:
        print("  No customers met the threshold.")
    for gap, line, income, kids, teens, spend, typical, count in sorted(
        results, key=lambda result: (-result[0], result[1])
    )[:10]:
        print(
            f"  Line {line:,} | income {income:,.0f} | {kids:g} kids, {teens:g} teens"
            f" | spent {spend:,.0f} vs. peer median {typical:,.1f}"
            f" ({count} peers, {gap:,.1f} difference)"
        )


def main():
    households = defaultdict(list)
    flagged = []
    missing = 0
    for line, values, problems in read_customers():
        review(values, problems)
        if problems:
            flagged.append((line, problems))
        elif any(values.get(name) is None for name in REQUIRED):
            missing += 1
        else:
            income, kids, teens, spend = (values[name] for name in REQUIRED)
            households[kids, teens].append((line, income, kids, teens, spend))

    print("Customer records to check")
    print("Line numbers refer to the CSV, with the header on line 1.")
    print("Income below 10,000 or above 100,000 is a review flag. Confirm values before correcting them.")
    print(f"Flagged {len(flagged):,} records.")
    for line, problems in flagged:
        print(f"  Line {line:,} | {', '.join(problems)}")

    compared, higher, lower = compare_spending(households)
    eligible = sum(map(len, households.values()))
    print("\nWho spends much more or less than similar customers?")
    print("Spending is the recorded total for five product categories, excluding gold products.")
    print("Peers have the same numbers of kids and teens. We use up to 20 other")
    print("customers with the closest incomes within 10,000, and require at least 10.")
    print("A large gap is at least 100 and at least 50% of the peer median.")
    print(
        f"Compared {compared:,} customers. Skipped {len(flagged):,} flagged records,"
        f" {missing:,} with missing comparison values, and {eligible - compared:,} with too few peers."
    )
    print_examples("Spends more than peers", higher)
    print_examples("Spends less than peers", lower)


if __name__ == "__main__":
    main()
