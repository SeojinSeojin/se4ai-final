"""Show Sam how a limited contact budget can be allocated and explained."""

from dataclasses import dataclass
from itertools import chain
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean

import ezr


PROFILE = ("RECENCY", "MNTWINES", "MNTREGULARPRODS")
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
OUTCOMES = (*PURCHASES, "RESPONSE+", "CUSTOMER_DAYS+")
NEIGHBORS = 25
CONTACT_SHARE = 0.20


@dataclass
class Estimate:
    customer: int
    profile: list
    neighbors: list
    response: float
    purchases: float
    tenure: float
    score: float


def rank_customers():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    header = next(source)
    positions = {name: i for i, name in enumerate(header)}
    profile_indices = [positions[name] for name in PROFILE]
    outcome_indices = [positions[name] for name in OUTCOMES]
    customers = list(enumerate(source, start=1))
    Random(42).shuffle(customers)
    split = len(customers) * 4 // 5
    historical, candidates = customers[:split], customers[split:]

    def profile(row):
        return [row[i] for i in profile_indices]

    examples = []
    purchase_scale, tenure_scale = ezr.Num(), ezr.Num()
    for customer, row in historical:
        values = [row[i] for i in outcome_indices]
        if "?" in values:
            continue
        web, catalog, store, response, tenure = values
        purchases = web + catalog + store
        ezr.add(purchase_scale, purchases)
        ezr.add(tenure_scale, tenure)
        examples.append((customer, profile(row), response, purchases, tenure))

    # Fit similarity scales only on the historical customer profiles.
    profiles = ezr.Tbl(chain([PROFILE], (example[1] for example in examples)))
    ranked = []
    for customer, row in candidates:
        current = profile(row)
        neighbors = sorted(
            examples, key=lambda example: ezr.xdist(profiles, current, example[1])
        )[:NEIGHBORS]
        response = mean(example[2] for example in neighbors)
        purchases = mean(example[3] for example in neighbors)
        tenure = mean(example[4] for example in neighbors)
        score = (
            0.50 * response
            + 0.25 * mean(ezr.norm(purchase_scale, example[3]) for example in neighbors)
            + 0.25 * mean(ezr.norm(tenure_scale, example[4]) for example in neighbors)
        )
        ranked.append(Estimate(customer, current, neighbors, response, purchases, tenure, score))
    return sorted(ranked, key=lambda estimate: (-estimate.score, estimate.customer))


def describe(profile):
    recency, wine, regular = ("unknown" if value == "?" else f"{value:g}" for value in profile)
    return (
        f"Days since last purchase {recency}, wine spending {wine}, "
        f"regular-product spending {regular}"
    )


def evidence(estimate):
    return (
        f"{sum(example[2] == 1 for example in estimate.neighbors)} of "
        f"{len(estimate.neighbors)} similar customers responded ({estimate.response:.0%}). "
        f"They averaged {estimate.purchases:.1f} purchases across web, catalog and stores "
        f"and {estimate.tenure:,.0f} days as customers."
    )


def main():
    ranked = rank_customers()
    slots = ceil(len(ranked) * CONTACT_SHARE)
    cutoff = ranked[slots - 1]
    contact, skip = ranked[0], ranked[-1]
    print("Mail and phone budget")
    print(f"Assumed budget: {slots} of {len(ranked)} customers (about {CONTACT_SHARE:.0%}).")
    print("Customer numbers refer to data rows, counting from 1 after the header.")
    print("Each recommendation uses the 25 closest customers from a separate historical group.")
    print("Similarity uses time since last purchase, wine spending and regular-product spending.")
    print("The ranking gives response half the weight, and purchase count and tenure a quarter each.")
    print("Tenure measures how long someone has been a customer so far.")
    print()
    print(f"Skip customer {skip.customer} this round")
    print(f"  {describe(skip.profile)}.")
    print(f"  {evidence(skip)}")
    print(f"  At the budget cutoff: {evidence(cutoff)}")
    print(
        "  Their combined score falls below the budget cutoff "
        f"({skip.score:.1%} versus {cutoff.score:.1%} of the maximum score). "
        "Use the available contact slots for higher-ranked customers."
    )
    print()
    print(f"Contact customer {contact.customer}")
    print(f"  {describe(contact.profile)}.")
    print(f"  {evidence(contact)}")
    print("  Five closest historical customers and their recorded campaign responses:")
    for customer, profile, response, _, _ in contact.neighbors[:5]:
        print(f"  Customer {customer} — responded {'yes' if response == 1 else 'no'}. {describe(profile)}.")


if __name__ == "__main__":
    main()
