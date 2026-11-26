"""Show Sam how a small contact list could be justified with campaign history."""

import csv
import random
from bisect import bisect_left, bisect_right
from heapq import nsmallest
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
FEATURES = (
    "purchases", "spend", "recency", "tenure",
)
NEIGHBORS = 20
EXAMPLE_CONTACTS = 3
EXAMPLE_SKIPS = 3


def parse_cell(header, value):
    value = value.strip()
    if value in ("?", ""):
        return None
    return float(value) if header[0].isupper() else value


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for number, row in enumerate(csv.DictReader(source), start=1):
            values = {
                name: parse_cell(name, value)
                for name, value in row.items()
                if not name.endswith("X")
            }
            counts = [values[name] for name in PURCHASES]
            profile = (
                sum(counts) if None not in counts else None,
                values["MNTTOTAL"],
                values["RECENCY"],
                values["CUSTOMER_DAYS+"],
            )
            yield number, profile, values["RESPONSE+"]


def reference_distributions(history):
    return tuple(
        sorted(profile[index] for _, profile, _ in history if profile[index] is not None)
        for index in range(len(FEATURES))
    )


def percentiles(profile, distributions):
    ranks = []
    for value, distribution in zip(profile, distributions):
        if value is None or not distribution:
            ranks.append(None)
        else:
            lo = bisect_left(distribution, value)
            hi = bisect_right(distribution, value)
            ranks.append((lo + hi) / (2 * len(distribution)))
    return tuple(ranks)


def distance(left, right):
    # Missing fields contribute maximum uncertainty rather than a match.
    gaps = [
        abs(a - b) if a is not None and b is not None else 1.0
        for a, b in zip(left, right)
    ]
    return sum(gaps) / len(gaps)


def rank_candidates(candidates, history, distributions):
    references = [
        (number, profile, response, percentiles(profile, distributions))
        for number, profile, response in history
    ]
    ranked = []
    for number, profile in candidates:
        ranks = percentiles(profile, distributions)
        neighbors = nsmallest(
            NEIGHBORS,
            references,
            key=lambda reference: (distance(ranks, reference[3]), reference[0]),
        )
        responded = sum(response == 1 for _, _, response, _ in neighbors)
        activity = (ranks[0], ranks[1], None if ranks[2] is None else 1 - ranks[2])
        buying_score = sum(0.5 if value is None else value for value in activity) / 3
        priority = 0.75 * responded / len(neighbors) + 0.25 * buying_score
        ranked.append((priority, number, profile, responded, neighbors))
    return sorted(ranked, key=lambda result: (-result[0], result[1]))


def display(value):
    return "unknown" if value is None else f"{value:,.1f}".removesuffix(".0")


def describe(profile):
    purchases, spend, recency, tenure = map(display, profile)
    since_purchase = "1 day" if profile[2] == 1 else f"{recency} days"
    return (
        f"purchases {purchases}, total spend {spend}, "
        f"time since last purchase {since_purchase}, days as a customer {tenure}"
    )


def explain_skip(result, medians):
    _, number, profile, responded, neighbors = result
    print(f"  Customer #{number}. {responded} of {len(neighbors)} similar customers responded.")
    explanations = (
        "They made {} purchases across web, catalog and store. A typical past customer made {}.",
        "They spent {} in total. A typical past customer spent {}.",
        "Their last purchase was {} days ago. The typical gap was {} days.",
    )
    for index, explanation in enumerate(explanations):
        value, typical = profile[index], medians[index]
        if value is None or typical is None:
            continue
        weaker = value > typical if index == 2 else value < typical
        if weaker:
            print("    " + explanation.format(display(value), display(typical)))


def main():
    customers = list(load_customers())
    random.Random(42).shuffle(customers)
    split = len(customers) // 5
    # Candidate outcomes are withheld from both scoring and explanations.
    candidates = [(number, profile) for number, profile, _ in customers[:split]]
    history = [customer for customer in customers[split:] if customer[2] in (0, 1)]
    distributions = reference_distributions(history)
    medians = [median(values) if values else None for values in distributions]
    ranked = rank_candidates(candidates, history, distributions)

    print("Sam's mail and phone shortlist")
    print(f"Demo budget covers {EXAMPLE_CONTACTS} of {len(candidates):,} sample customers.")
    print("The sample comes from past records, with its campaign responses hidden for this exercise.")
    print("Customer numbers count data rows starting after the header.")
    print(f"Across the {len(history):,} past customers, {sum(row[2] == 1 for row in history) / len(history):.0%} responded.")
    print("The ranking gives most weight to past responses from similar shoppers,")
    print("then favors customers who bought more, spent more and shopped more recently.")
    print("Time as a customer helps find similar shoppers. Future retention and")
    print("separate results for mail and phone are unavailable in these records.")

    print("\nWho to contact and how similar customers responded")
    for _, number, profile, responded, neighbors in ranked[:EXAMPLE_CONTACTS]:
        print(f"  Customer #{number} ({describe(profile)}).")
        print(f"    {responded} of {len(neighbors)} similar past customers responded. Here are the five closest:")
        for past_number, past_profile, response, _ in neighbors[:5]:
            outcome = "responded" if response == 1 else "did not respond"
            print(f"    #{past_number} {outcome} ({describe(past_profile)}).")

    print("\nWho to skip first and why")
    for result in reversed(ranked[-EXAMPLE_SKIPS:]):
        explain_skip(result, medians)
    print("\nKeep the remaining customers on hold for this budget.")


if __name__ == "__main__":
    main()
