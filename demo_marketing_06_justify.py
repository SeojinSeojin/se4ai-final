"""Demonstrate how to explain a small outreach shortlist using historical records."""

import csv
import random
from bisect import bisect_left, bisect_right
from pathlib import Path


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
MATCH_FIELDS = (
    ("RECENCY", "days since last purchase"),
    ("MNTTOTAL", "past spend"),
    ("NUMWEBPURCHASES+", "web purchases"),
    ("NUMCATALOGPURCHASES+", "catalog purchases"),
    ("NUMSTOREPURCHASES+", "store purchases"),
)
BATCH_SIZE = 10
CONTACT_BUDGET = 3
NEIGHBOR_COUNT = 9


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        return [
            (
                line,
                {
                    name: (
                        None if row[name] == "?" else
                        float(row[name]) if name[0].isupper() else row[name]
                    )
                    for name in columns
                },
            )
            for line, row in enumerate(reader, start=2)
        ]


def historical_values(history, field):
    return sorted(row[field] for _, row in history if row[field] is not None)


def percentile(value, reference):
    if value is None or not reference:
        return 0.5
    return (bisect_left(reference, value) + bisect_right(reference, value)) / (
        2 * len(reference)
    )


def comparable_customers(customer, history, ranges):
    distances = []
    for line, past in history:
        if past["RESPONSE+"] not in (0, 1):
            continue
        differences = [
            min(1, abs(customer[field] - past[field]) / span)
            for field, span in ranges.items()
            if customer[field] is not None and past[field] is not None
        ]
        if differences:
            # Missing fields supply no evidence of similarity.
            missing = len(ranges) - len(differences)
            distance = (sum(differences) + missing) / len(ranges)
            distances.append((distance, line, past))
    distances.sort()
    return distances[:NEIGHBOR_COUNT]


def profile(row):
    return ", ".join(
        f"{label}: {row[field]:,.0f}" if row[field] is not None else f"{label}: unknown"
        for field, label in MATCH_FIELDS
    )


def main():
    customers = read_customers()
    random.Random(42).shuffle(customers)
    batch, history = customers[:BATCH_SIZE], customers[BATCH_SIZE:]
    ranges = {}
    for field, _ in MATCH_FIELDS:
        values = historical_values(history, field)
        if values and values[-1] > values[0]:
            ranges[field] = values[-1] - values[0]

    spend = historical_values(history, "MNTTOTAL")
    tenure = historical_values(history, "CUSTOMER_DAYS+")
    ranked = []
    for line, customer in batch:
        neighbors = comparable_customers(customer, history, ranges)
        yes = sum(past["RESPONSE+"] == 1 for _, _, past in neighbors)
        parts = (
            0.7 * yes / len(neighbors) if neighbors else 0,
            0.2 * percentile(customer["MNTTOTAL"], spend),
            0.1 * percentile(customer["CUSTOMER_DAYS+"], tenure),
        )
        ranked.append((sum(parts), line, customer, neighbors, yes, parts))

    ranked.sort(key=lambda result: (-result[0], result[1]))
    contacts = [result for result in ranked if result[3] and result[4]][:CONTACT_BUDGET]
    contact_lines = {result[1] for result in contacts}

    print(f"Outreach example for Sam | {len(batch)} customers, up to {CONTACT_BUDGET} contacts")
    print("Customer numbers below are CSV line numbers. This is a demonstration with")
    print("a random batch whose recorded campaign responses were hidden from the ranking.")
    print("We match on past shopping activity and assume it was known before outreach.")
    print("Priority balances how often similar customers responded (70%), past spend")
    print("(20%), and time as a customer (10%). Tenure shows the length of the")
    print("relationship so far. The data gives no measure of future retention.")
    print("Missing spend or tenure gets a middle ranking for that factor.")

    print("\nCONTACT")
    if not contacts:
        print("No customer had a similar customer with a recorded yes.")
    for _, line, customer, neighbors, yes, _ in contacts:
        print(f"Customer {line} | {yes} of {len(neighbors)} similar customers responded.")
        print(f"  Their shopping history | {profile(customer)}")
        for _, past_line, past in neighbors:
            response = "Yes" if past["RESPONSE+"] == 1 else "No"
            print(f"  Customer {past_line} | Responded? {response} | {profile(past)}")

    print("\nSKIP FOR THIS ROUND")
    for score, line, _, neighbors, yes, parts in ranked:
        if line in contact_lines:
            continue
        if not neighbors:
            reason = "There is too little comparable shopping history to judge response."
        elif not yes:
            reason = f"None of the {len(neighbors)} similar customers responded."
        else:
            cutoff_score, cutoff_line, _, _, _, cutoff_parts = contacts[-1]
            labels = (
                "a smaller share of similar customers responded",
                "they had lower past spending",
                "they had a shorter customer history",
            )
            # Cite only the factor that contributed most to the lower priority.
            gaps = [selected - skipped for selected, skipped in zip(cutoff_parts, parts)]
            factor = max(range(len(gaps)), key=gaps.__getitem__)
            if score == cutoff_score:
                reason = f"They tied customer {cutoff_line} for the last slot. CSV order broke the tie."
            else:
                reason = (
                    f"The budget went to higher-priority customers. Compared with "
                    f"customer {cutoff_line} in the last slot, the main difference was that "
                    f"{labels[factor]}."
                )
            reason += f" {yes} of their {len(neighbors)} similar customers responded."
        print(f"Customer {line} | {reason}")


if __name__ == "__main__":
    main()
