"""Explain contact priorities for the grocery and wine marketing data."""

import csv
import random
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SPEND = "MNTTOTAL"
TENURE = "CUSTOMER_DAYS+"
RESPONSE = "RESPONSE+"
RECENCY = "RECENCY"
PAST_OFFERS = "ACCEPTEDCMPOVERALL"
MATCH_FIELDS = (RECENCY, SPEND, PAST_OFFERS)
NEIGHBOR_COUNT = 12
CONTACT_SLOTS = 3


@dataclass
class Customer:
    row: int
    values: dict


@dataclass
class Priority:
    customer: Customer
    neighbors: list
    response_rate: float
    spend_rank: float
    tenure_rank: float

    @property
    def score(self):
        return (2 * self.response_rate + self.spend_rank + self.tenure_rank) / 4


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        return [
            Customer(
                row_number,
                {
                    name: None if value.strip() == "?" else
                    float(value) if name[0].isupper() else value.strip()
                    for name, value in row.items()
                    if not name.endswith("X")
                },
            )
            for row_number, row in enumerate(reader, start=2)
        ]


def observed(customers, field):
    return sorted(
        customer.values[field]
        for customer in customers
        if customer.values[field] is not None
    )


def distance(customer, historical, ranges):
    differences = []
    for field, (low, high) in ranges.items():
        if high == low:
            continue
        left, right = customer.values[field], historical.values[field]
        difference = (
            1.0 if left is None or right is None
            else min(1.0, abs(left - right) / (high - low))
        )
        differences.append(difference)
    return sum(differences) / len(differences) if differences else 0.0


def percentile(value, reference):
    if value is None or not reference:
        return 0.5
    lower = bisect_left(reference, value)
    upper = bisect_right(reference, value)
    return (lower + upper) / (2 * len(reference))


def rank_customers(candidates, history):
    ranges = {}
    for field in MATCH_FIELDS:
        values = observed(history, field)
        if values:
            ranges[field] = (values[0], values[-1])
    spend = observed(history, SPEND)
    tenure = observed(history, TENURE)
    priorities = []
    for customer in candidates:
        neighbors = sorted(
            history,
            key=lambda other: (distance(customer, other, ranges), other.row),
        )[:NEIGHBOR_COUNT]
        response_rate = sum(other.values[RESPONSE] for other in neighbors) / len(neighbors)
        priorities.append(
            Priority(
                customer,
                neighbors,
                response_rate,
                percentile(customer.values[SPEND], spend),
                percentile(customer.values[TENURE], tenure),
            )
        )
    return sorted(priorities, key=lambda item: (-item.score, item.customer.row))


def number(value):
    return "unknown" if value is None else f"{value:,.0f}"


def profile(customer):
    values = customer.values
    day = "day" if values[RECENCY] == 1 else "days"
    offer = "offer" if values[PAST_OFFERS] == 1 else "offers"
    return (
        f"{number(values[RECENCY])} {day} since last purchase, "
        f"{number(values[SPEND])} recorded spend, "
        f"{number(values[PAST_OFFERS])} earlier {offer} accepted"
    )


def explain_skip(priority, baseline, typical_spend, typical_tenure):
    values = priority.customer.values
    count = len(priority.neighbors)
    responded = round(priority.response_rate * count)
    print(f"  Skip CSV row {priority.customer.row} for this round.")
    print(f"    {responded} of {count} similar customers responded "
          f"({priority.response_rate:.0%} versus {baseline:.0%} across the history).")
    print(f"    Recorded spend was {number(values[SPEND])} "
          f"versus a typical {number(typical_spend)}. "
          f"They had been a customer for {number(values[TENURE])} days "
          f"versus a typical {number(typical_tenure)} days.")


def show_evidence(priority):
    customer = priority.customer
    count = len(priority.neighbors)
    responded = round(priority.response_rate * count)
    print(f"  Contact CSV row {customer.row} ({profile(customer)}, "
          f"{number(customer.values[TENURE])} days as a customer).")
    print(f"    {responded} of {count} similar customers responded. "
          "Here are the five closest matches.")
    for other in priority.neighbors[:5]:
        response = "Yes" if other.values[RESPONSE] == 1 else "No"
        print(f"    Row {other.row:>4} | Responded? {response:3} | {profile(other)}")


def main():
    customers = read_customers()
    profiles = {}
    for customer in customers:
        key = tuple(value for field, value in customer.values.items() if field != RESPONSE)
        profiles.setdefault(key, []).append(customer)
    groups = list(profiles.values())
    random.Random(6).shuffle(groups)
    cutoff = len(groups) * 4 // 5
    history = []
    for group in groups[:cutoff]:
        responses = {customer.values[RESPONSE] for customer in group} - {None}
        if responses in ({0}, {1}):
            history.append(next(customer for customer in group
                                if customer.values[RESPONSE] in responses))
    candidates = [group[0] for group in groups[cutoff:]]
    priorities = rank_customers(candidates, history)
    baseline = sum(customer.values[RESPONSE] for customer in history) / len(history)
    typical_spend = median(observed(history, SPEND))
    typical_tenure = median(observed(history, TENURE))

    print("Who should Sam contact with a limited mail and phone budget?")
    print(f"I ranked {len(candidates):,} candidates using {len(history):,} other customers "
          "whose responses are known. Candidate responses were hidden from the ranking.")
    print("Identical profiles count once because the file has no customer IDs. "
          "Profiles with conflicting responses were left out of the comparison history.")
    print(f"For this example, I assumed {CONTACT_SLOTS} contact slots. "
          "Row numbers identify records in the CSV, counting the header as row 1.")
    print("I match customers on days since last purchase, recorded spend and earlier offers accepted.")
    print("Similar customers’ response rate gets half the weight. Recorded spend and time "
          "as a customer each get a quarter, based on how they rank against the history.")
    print("Recorded spend reflects past buying. Time as a customer is a rough stand-in "
          "for loyalty. The data gives no future purchases or retention outcomes.")
    print()
    print("Who to skip and why (three lowest priorities)")
    for priority in reversed(priorities[-CONTACT_SLOTS:]):
        explain_skip(priority, baseline, typical_spend, typical_tenure)
    print()
    print("Who to contact and how their closest matches responded")
    for priority in priorities[:CONTACT_SLOTS]:
        show_evidence(priority)


if __name__ == "__main__":
    main()
