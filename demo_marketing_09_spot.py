"""Flag questionable records and compare customer spending with local peers."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SPENDING = {
    "MNTWINES": "wine spending",
    "MNTFRUITS": "fruit spending",
    "MNTMEATPRODUCTS": "meat spending",
    "MNTFISHPRODUCTS": "fish spending",
    "MNTSWEETPRODUCTS": "sweets spending",
    "MNTGOLDPRODS": "gold product spending",
    "MNTTOTAL": "reported total spending",
    "MNTREGULARPRODS": "reported regular product spending",
}
MATCH_FIELDS = ("INCOME", "KIDHOME", "TEENHOME", "MNTTOTAL")
MAX_PEERS = 30
MIN_PEERS = 10
INCOME_WINDOW = 0.20


def read_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        headers = next(reader)
        for fields in reader:
            customer = {}
            for header, value in zip(headers, fields, strict=True):
                if header.endswith("X"):
                    continue
                name = header.rstrip("+-")
                if value == "?":
                    customer[name] = None
                elif header[0].isupper():
                    customer[name] = float(value)
                else:
                    customer[name] = value
            yield reader.line_num, customer


def income_limits(customers):
    incomes = sorted(
        customer["INCOME"]
        for _, customer in customers
        if customer["INCOME"] is not None and 0 < customer["INCOME"] < math.inf
    )
    if len(incomes) < 4:
        return 0, math.inf
    # Lower incomes are better compared by their ratios. Use the original
    # scale for the upper fence so large extra-digit values stand out.
    log_low, _, log_high = quantiles([math.log(value) for value in incomes], method="inclusive")
    low, _, high = quantiles(incomes, method="inclusive")
    return math.exp(log_low - 1.5 * (log_high - log_low)), high + 1.5 * (high - low)


def data_issues(customer, income_low, income_high):
    issues = []
    for field, label in {"INCOME": "income", **SPENDING}.items():
        value = customer[field]
        if value is not None and (not math.isfinite(value) or value < 0):
            issues.append(f"{label} is {value:,.0f}")

    income = customer["INCOME"]
    if income is not None and math.isfinite(income) and income >= 0:
        if income == 0:
            issues.append("income is zero")
        elif income < income_low or income > income_high:
            issues.append(f"income of {income:,.0f} is unusually {'low' if income < income_low else 'high'}")

    for field, label in (("KIDHOME", "children"), ("TEENHOME", "teens")):
        count = customer[field]
        if count is not None and (not count.is_integer() or count < 0):
            issues.append(f"number of {label} at home is {count:g}")
    return issues


def spending_comparisons(customers):
    households = defaultdict(list)
    for line, customer in customers:
        income, kids, teens, spending = (customer[field] for field in MATCH_FIELDS)
        households[kids, teens].append((income, line, spending))

    higher, lower = [], []
    compared = 0
    for (kids, teens), group in households.items():
        for income, line, spending in group:
            peers = sorted(
                (abs(other_income - income), other_line, other_spending)
                for other_income, other_line, other_spending in group
                if other_line != line and abs(other_income - income) <= income * INCOME_WINDOW
            )[:MAX_PEERS]
            if len(peers) < MIN_PEERS:
                continue
            compared += 1
            peer_spending = [peer[2] for peer in peers]
            typical = median(peer_spending)
            cutoffs = quantiles(peer_spending, n=20, method="inclusive")
            difference = spending - typical
            result = (abs(difference), line, income, kids, teens, spending, typical, len(peers))
            if spending > cutoffs[-1] and spending >= 2 * typical:
                higher.append(result)
            elif spending < cutoffs[0] and spending <= typical / 2:
                lower.append(result)
    return compared, higher, lower


def print_results(title, results):
    print(f"\n{title} ({len(results)} records)")
    for _, line, income, kids, teens, spending, typical, count in sorted(
        results, key=lambda result: (-result[0], result[1])
    ):
        print(
            f"  CSV line {line:,} | income {income:,.0f} | children {kids:.0f}, teens {teens:.0f}"
            f" | spent {spending:,.0f} vs. {typical:,.1f} typical ({count} peers)"
        )


def main():
    customers = list(read_customers(DATA))
    income_low, income_high = income_limits(customers)
    print(f"Customer spending review | {len(customers):,} records")
    print("CSV line numbers identify records. The header is line 1.")
    print("\n1. Possible data entry errors")
    print(f"Check incomes below {income_low:,.0f} or above {income_high:,.0f},"
          " negative spending, and invalid household counts.")
    eligible = []
    flagged = incomplete = 0
    for line, customer in customers:
        issues = data_issues(customer, income_low, income_high)
        if issues:
            flagged += 1
            print(f"  CSV line {line:,} | " + ", ".join(issues))
        elif any(customer[field] is None for field in MATCH_FIELDS):
            incomplete += 1
        else:
            eligible.append((line, customer))
    print(f"{flagged} records to verify against the customer or transaction records.")

    compared, higher, lower = spending_comparisons(eligible)
    print("\n2. Customers spending far more or less than similar households")
    print("Reported total spending covers wine, fruit, meat, fish, and sweets.")
    print("We use up to 30 of the closest incomes within 20%, with the same numbers")
    print("of children and teens at home.")
    print("A result must fall outside the middle 90% of peer spending and be at")
    print("least twice or at most half the typical peer spend (the median).")
    print(f"Compared {compared:,} records. Skipped {flagged} flagged, {incomplete} missing")
    print(f"comparison data, and {len(eligible) - compared} with fewer than 10 peers.")
    print_results("Spent far more", higher)
    print_results("Spent far less", lower)


if __name__ == "__main__":
    main()
