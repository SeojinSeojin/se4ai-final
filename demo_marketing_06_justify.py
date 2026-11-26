"""Explain a small direct-marketing pilot using historical customer matches."""

import csv
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from random import Random
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
NEIGHBORS = 12
PILOT_SIZE = 3

# Use behavior that can be checked before making a contact decision.
PROFILE = {
    "RECENCY": "days since last purchase",
    "MNTWINES": "recorded wine spend",
    "MNTREGULARPRODS": "recorded regular-product spend",
    "NUMWEBPURCHASES+": "web purchases",
    "NUMCATALOGPURCHASES+": "catalog purchases",
    "NUMSTOREPURCHASES+": "store purchases",
    "CUSTOMER_DAYS+": "days as a customer",
}
RESPONSE = "RESPONSE+"


@dataclass
class Customer:
    record: int
    values: dict


def read_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        table = csv.reader(source)
        headers = [header.strip() for header in next(table)]
        active = [(i, name) for i, name in enumerate(headers)
                  if not name.endswith("X")]
        customers = []
        seen = set()
        for record, row in enumerate(table, start=1):
            signature = tuple(row[i].strip() for i, _ in active)
            if signature in seen:
                continue
            seen.add(signature)
            values = {}
            for i, name in active:
                value = row[i].strip()
                if value == "?":
                    values[name] = None
                elif name[0].isupper():
                    values[name] = float(value)
                else:
                    values[name] = value
            customers.append(Customer(record, values))
    return customers


def scales_for(history):
    scales = {}
    for field in PROFILE:
        values = sorted(person.values[field] for person in history
                        if person.values[field] is not None)
        if len(values) > 1:
            # Trim extreme values when choosing a scale for each measure.
            last = len(values) - 1
            span = values[round(last * .95)] - values[round(last * .05)]
            if span:
                scales[field] = span
    return scales


def distance(customer, example, scales):
    gaps = []
    for field, span in scales.items():
        left, right = customer.values[field], example.values[field]
        if left is not None and right is not None:
            gaps.append(min(1.0, abs(left - right) / span) ** 2)
    # Require most profile measures to be comparable.
    if len(gaps) < max(1, (len(scales) + 1) // 2):
        return float("inf")
    return sqrt(sum(gaps) / len(gaps))


def closest(customer, history, scales):
    ranked = sorted((distance(customer, example, scales), example.record, example)
                    for example in history)
    return [example for gap, _, example in ranked[:NEIGHBORS] if gap < float("inf")]


def response_count(examples):
    return sum(example.values[RESPONSE] == 1 for example in examples)


def describe(customer):
    return ", ".join(f"{label} {customer.values[field]:g}"
                     for field, label in PROFILE.items()
                     if customer.values[field] is not None)


def explain_skip(customer, examples, history_medians):
    print(f"  Customer record {customer.record} — defer.")
    print(f"    Only {response_count(examples)} of {len(examples)} similar "
          "past customers responded.")
    comparisons = []
    for field, typical in history_medians.items():
        value = customer.values[field]
        if value is None:
            continue
        gap = value - typical
        unfavorable = gap > 0 if field == "RECENCY" else gap < 0
        if unfavorable:
            comparisons.append((abs(gap) / max(abs(typical), 1), field, value, typical))
    for _, field, value, typical in sorted(comparisons, reverse=True)[:2]:
        print(f"    For {PROFILE[field]}, this customer recorded {value:g}, compared with "
              f"{typical:g} for a typical customer in the reference group.")
    if not comparisons:
        print("    The low response among comparable customers is the reason to defer.")


def main():
    customers = read_customers(DATA)
    Random(42).shuffle(customers)
    split = len(customers) * 4 // 5
    history = [customer for customer in customers[:split]
               if customer.values[RESPONSE] in (0, 1)]
    candidates = customers[split:]
    baseline = response_count(history) / len(history)
    scales = scales_for(history)
    history_medians = {
        field: median(customer.values[field] for customer in history
                      if customer.values[field] is not None)
        for field in scales
    }

    ranked = []
    for customer in candidates:
        examples = closest(customer, history, scales)
        if len(examples) == NEIGHBORS:
            ranked.append((response_count(examples), customer, examples))
    ranked.sort(key=lambda entry: (-entry[0], entry[1].record))

    print("Sam's mail and phone pilot")
    print(f"I compared {len(ranked)} candidate records with {len(history)} "
          "historical records with known responses.")
    print("Record numbers count data rows from 1, excluding the header. Identical records are counted once.")
    print("Matches use past shopping and time as a customer. Those measures "
          "describe engagement, while the response count drives the ranking.")
    print("The file records campaign response but gives no channel-specific "
          "results or future purchase or retention outcomes.")
    print(f"Across the reference group, {baseline:.0%} "
          "responded to the recorded campaign.")

    print("\nWho to contact first")
    selected = [entry for entry in ranked
                if entry[0] / NEIGHBORS > baseline]
    for responses, customer, examples in selected[:PILOT_SIZE]:
        print(f"  Customer record {customer.record} — {responses} of "
              f"{len(examples)} similar past customers responded.")
        print(f"    Candidate profile: {describe(customer)}.")
        print("    Three closest examples, in order:")
        for example in examples[:3]:
            outcome = "Responded" if example.values[RESPONSE] == 1 else "Did not respond"
            print(f"    Record {example.record} — {outcome}. {describe(example)}.")
    if not selected:
        print("  No candidate cleared the reference response rate.")

    print("\nWho to skip for this round, and why")
    deferred = [entry for entry in reversed(ranked)
                if entry[0] / NEIGHBORS <= baseline]
    for _, customer, examples in deferred[:PILOT_SIZE]:
        explain_skip(customer, examples, history_medians)
    if not deferred:
        print("  No candidate fell at or below the reference response rate.")


if __name__ == "__main__":
    main()
