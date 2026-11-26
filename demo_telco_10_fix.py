"""Compare observed churn for customers eligible for two retention offers."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ONE_YEAR = "One_year"
MIN_PER_GROUP = 10
INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber internet", "No": "No internet"}
TENURE_BANDS = ((1, 12), (13, 24), (25, 48), (49, 72))


@dataclass(frozen=True)
class Comparison:
    baseline: float
    alternative: float
    covered: int
    eligible: int
    peers: int

    @property
    def gap(self):
        return self.baseline - self.alternative


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        # The MOOT suffix describes the column's role, not its name.
        columns = {
            header.rstrip("+-"): header
            for header in reader.fieldnames
            if not header.endswith("X")
        }
        fields = ("tenure", "internetService", "techSupport", "contract",
                  "paymentMethod", "churn")
        for row in reader:
            customer = {name: row[columns[name]].strip() for name in fields}
            if customer["churn"] in ("Yes", "No") and customer["tenure"] not in ("?", ""):
                # Tenure is a count of months even though the header is lowercase.
                customer["tenure"] = int(customer["tenure"])
                yield customer


def payment_group(customer):
    payment = customer["paymentMethod"]
    if payment in ("?", ""):
        return None
    return payment == "Electronic_check"


def compare(customers, field, baseline, alternative, match):
    groups = defaultdict(lambda: {baseline: [], alternative: []})
    eligible = 0
    for customer in customers:
        value = customer[field]
        if value not in (baseline, alternative):
            continue
        eligible += value == baseline
        key = match(customer)
        if None not in key:
            groups[key][value].append(customer["churn"] == "Yes")

    covered = peers = churned = 0
    expected = 0.0
    for group in groups.values():
        current, other = group[baseline], group[alternative]
        if min(len(current), len(other)) < MIN_PER_GROUP:
            continue
        covered += len(current)
        peers += len(other)
        churned += sum(current)
        expected += len(current) * sum(other) / len(other)

    if not covered:
        return None
    return Comparison(churned / covered, expected / covered, covered, eligible, peers)


def describe(result):
    change = "lower" if result.gap >= 0 else "higher"
    return (
        f"{result.baseline:.1%} current vs. {result.alternative:.1%} comparison churn "
        f"({100 * abs(result.gap):.1f} percentage points {change}; "
        f"{result.covered:,} of {result.eligible:,} eligible customers covered, "
        f"{result.peers:,} comparison customers)"
    )


def support_answer(customers):
    print("1. Free tech support for first-year month-to-month customers")
    eligible = [
        c for c in customers
        if c["contract"] == MONTHLY and 1 <= c["tenure"] <= 12
        and c["internetService"] in ("DSL", "Fiber_optic")
    ]
    result = compare(
        eligible, "techSupport", "No", "Yes",
        lambda c: ((c["tenure"] - 1) // 3, c["internetService"], payment_group(c)),
    )
    if result:
        print(f"   {describe(result)}.")
        print("   The offer targets internet customers who do not already have tech support.")
    else:
        print("   Too few comparable customers to estimate a churn difference.")


def contract_answer(customers):
    print("\n2. Discount to switch month-to-month customers to a one-year contract")
    ranked = []
    sparse = []
    for low, high in TENURE_BANDS:
        for service, label in INTERNET.items():
            segment = [
                c for c in customers
                if low <= c["tenure"] <= high and c["internetService"] == service
            ]
            name = f"{label}, {low}–{high} months"
            result = compare(
                segment, "contract", MONTHLY, ONE_YEAR,
                lambda c: (payment_group(c),),
            )
            if result:
                ranked.append((name, result))
            elif any(c["contract"] == MONTHLY for c in segment):
                sparse.append(name)

    ranked.sort(key=lambda item: item[1].gap, reverse=True)
    for position, (name, result) in enumerate(ranked, 1):
        print(f"   {position:2}. {name} — {describe(result)}")
    if sparse:
        print("   Too few comparable customers: " + "; ".join(sparse) + ".")


def main():
    customers = list(read_customers())
    support_answer(customers)
    contract_answer(customers)
    print(
        "\nHow to read these numbers: For tech support, peers are grouped by three-month "
        "tenure band, internet type and electronic-check use. For contracts, peers are "
        "grouped by electronic-check use within each internet and tenure segment. "
        "Each comparison uses groups with at least 10 customers on each side and "
        "weights peer churn to reflect the mix of eligible customers covered."
    )
    print(
        "\nThese are historical comparisons. Customers who already chose support or "
        "a longer contract may differ in other ways. The actual churn change and "
        "discount uptake need a randomized offer test."
    )


if __name__ == "__main__":
    main()
