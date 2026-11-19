"""Demonstrate a budget-limited outreach ranking using past campaign records."""

import csv
from bisect import bisect_right
from dataclasses import dataclass
from heapq import nsmallest
from pathlib import Path
from random import Random


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
FEATURES = {
    "RECENCY": "days since last purchase",
    "MNTTOTAL": "total product spend",
    "MNTWINES": "wine spend",
    "NUMWEBPURCHASES+": "web purchases",
    "NUMCATALOGPURCHASES+": "catalog purchases",
    "NUMSTOREPURCHASES+": "store purchases",
    "ACCEPTEDCMPOVERALL": "earlier offers accepted",
    "CUSTOMER_DAYS+": "days as a customer",
}
PEER_COUNT = 25


@dataclass
class Customer:
    number: int
    values: dict


@dataclass
class Recommendation:
    customer: Customer
    peers: list
    response_rate: float
    spend_rank: float
    tenure_rank: float

    @property
    def score(self):
        return 100 * (0.70 * self.response_rate + 0.20 * self.spend_rank
                      + 0.10 * self.tenure_rank)


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        customers = []
        for number, row in enumerate(reader, start=1):
            values = {}
            for name in columns:
                value = row[name].strip()
                if value == "?":
                    values[name] = None
                elif name[0].isupper():
                    values[name] = float(value)
                else:
                    values[name] = value
            customers.append(Customer(number, values))
    return customers


def percentile(value, history):
    if value is None or not history:
        return 0.5
    return bisect_right(history, value) / len(history)


def profiles(customers, distributions):
    return {
        customer.number: [
            None if customer.values[name] is None
            else percentile(customer.values[name], distributions[name])
            for name in FEATURES
        ]
        for customer in customers
    }


def distance(left, right):
    gaps = [abs(a - b) for a, b in zip(left, right)
            if a is not None and b is not None]
    # Penalize sparse matches so a single shared detail cannot imply a close match.
    return (sum(gaps) + len(left) - len(gaps)) / len(left)


def show_profile(customer):
    details = []
    for name, label in FEATURES.items():
        value = customer.values[name]
        details.append(f"{label} {'unknown' if value is None else format(value, 'g')}")
    return ", ".join(details)


def response_label(customer):
    return {1: "responded", 0: "did not respond"}.get(
        customer.values[RESPONSE], "response unknown"
    )


def describe(result):
    responders = sum(peer.values[RESPONSE] == 1 for peer in result.peers)
    print(f"  Customer record {result.customer.number} | priority {result.score:.1f}/100")
    print(f"    {show_profile(result.customer)}")
    print(f"    {responders} of {len(result.peers)} similar customers responded "
          f"({result.response_rate:.0%}).")
    for name, label, rank in (
        ("MNTTOTAL", "Past spending", result.spend_rank),
        ("CUSTOMER_DAYS+", "Time as a customer", result.tenure_rank),
    ):
        if result.customer.values[name] is None:
            print(f"    {label} is unknown, so it gets a middle rank.")
        else:
            print(f"    {label} matched or exceeded {rank:.0%} of historical customers.")


def main():
    customers = load_customers()
    Random(42).shuffle(customers)
    split = int(0.8 * len(customers))
    history = [customer for customer in customers[:split]
               if customer.values[RESPONSE] in (0, 1)]
    candidates = customers[split:]
    distributions = {
        name: sorted(customer.values[name] for customer in history
                     if customer.values[name] is not None)
        for name in FEATURES
    }
    vectors = profiles(history + candidates, distributions)
    results = []
    for customer in candidates:
        peers = nsmallest(
            PEER_COUNT, history,
            key=lambda peer: (distance(vectors[customer.number], vectors[peer.number]),
                              peer.number),
        )
        results.append(Recommendation(
            customer, peers, sum(peer.values[RESPONSE] == 1 for peer in peers) / len(peers),
            percentile(customer.values["MNTTOTAL"], distributions["MNTTOTAL"]),
            percentile(customer.values["CUSTOMER_DAYS+"], distributions["CUSTOMER_DAYS+"]),
        ))
    results.sort(key=lambda result: (-result.score, result.customer.number))
    budget = max(1, len(candidates) // 10)
    contact, defer = results[:budget], results[budget:]
    baseline = sum(customer.values[RESPONSE] == 1 for customer in history) / len(history)

    print("Mail and phone outreach priorities")
    print(f"With a budget for {budget} of {len(candidates)} customers (about 10%), "
          f"contact the top {budget}. The last spot scored {contact[-1].score:.1f}/100.")
    print(f"In the historical group, {baseline:.0%} responded. Priority gives 70% of the "
          "weight to response among similar customers, 20% to past spending, "
          "and 10% to time as a customer.")
    print("Past spending and time as a customer are clues about future buying and "
          "staying. The file has no follow-up purchase or retention outcomes.")
    print("Similar customers were matched on the shopping and offer history shown below. "
          "Record numbers count data rows starting at 1. Each candidate's own response "
          "was held out of the ranking.")

    print("\nWhy hold off on contacting these three low-priority customers?")
    for result in reversed(defer[-3:]):
        describe(result)
        print("    Their combined priority fell below the budget cutoff. "
              "Use the available contact slots for higher-ranked customers.")

    print("\nWho should we contact first, and how did similar customers respond?")
    for result in contact[:3]:
        describe(result)
        print("    Five closest historical matches, ordered by similarity:")
        for peer in result.peers[:5]:
            print(f"      Record {peer.number} {response_label(peer)} | {show_profile(peer)}")

    print("\nHow did the ranking do on the past campaign?")
    for label, group in (("Contact", contact), ("Hold off", defer)):
        outcomes = [result.customer.values[RESPONSE] for result in group
                    if result.customer.values[RESPONSE] in (0, 1)]
        if outcomes:
            responded = sum(outcomes)
            print(f"  {label} group had {responded:.0f} responses out of "
                  f"{len(outcomes)} recorded outcomes ({responded / len(outcomes):.0%}).")
    print("These are past campaign results. They do not measure the added effect "
          "of a new mailing or phone call.")


if __name__ == "__main__":
    main()
