"""Explain an illustrative campaign shortlist using historical customers."""

import csv
import math
from collections import Counter
from dataclasses import dataclass
from heapq import nsmallest
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
NEIGHBOR_COUNT = 15
DISPLAY_COUNT = 5
BUDGET_SHARE = 0.10
PURCHASE_COLUMNS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


@dataclass(frozen=True)
class Customer:
    row: int
    days_since_purchase: float | None
    wine_spend: float | None
    purchases: float | None
    tenure: float | None
    responded: bool

    @property
    def profile(self):
        return self.days_since_purchase, self.wine_spend, self.purchases, self.tenure


def parse_cell(header, value):
    value = value.strip()
    if header.endswith("X") or value in {"?", ""}:
        return None
    return float(value) if header[0].isupper() else value


def load_customers():
    customers = []
    seen = set()
    duplicates = 0
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row, raw in enumerate(csv.DictReader(source), start=2):
            values = {name: parse_cell(name, value) for name, value in raw.items()}
            response = values["RESPONSE+"]
            if response not in (0, 1):
                continue
            record = tuple(values.values())
            if record in seen:
                duplicates += 1
                continue
            seen.add(record)
            counts = [values[name] for name in PURCHASE_COLUMNS]
            purchases = sum(counts) if None not in counts else None
            customers.append(Customer(
                row, values["RECENCY"], values["MNTWINES"], purchases,
                values["CUSTOMER_DAYS+"], bool(response),
            ))
    return customers, duplicates


def profile_bounds(customers):
    """Scale each field by its middle 90% to limit the effect of outliers."""
    bounds = []
    for field in zip(*(customer.profile for customer in customers)):
        known = sorted(value for value in field if value is not None)
        if not known:
            bounds.append(None)
            continue
        last = len(known) - 1
        low, high = known[round(last * .05)], known[round(last * .95)]
        bounds.append((low, high) if low < high else (known[0], known[-1]))
    return bounds


def scaled_profile(customer, bounds):
    return tuple(
        (value - bound[0]) / (bound[1] - bound[0])
        if value is not None and bound and bound[0] < bound[1] else None
        for value, bound in zip(customer.profile, bounds)
    )


def distance(left, right):
    gaps = [min(1, abs(a - b)) for a, b in zip(left, right)
            if a is not None and b is not None]
    if len(gaps) < 2:
        return math.inf
    # One unknown field counts as half a full-scale difference.
    return (sum(gaps) + .5 * (len(left) - len(gaps))) / len(left)


def rank_customers(customers):
    bounds = profile_bounds(customers)
    profiles = {customer.row: scaled_profile(customer, bounds) for customer in customers}
    ranked = []
    for customer in customers:
        profile = profiles[customer.row]
        candidates = (
            (distance(profile, profiles[other.row]), other.row, other)
            for other in customers if other.row != customer.row
        )
        neighbors = [
            other for gap, _, other in nsmallest(NEIGHBOR_COUNT, candidates)
            if math.isfinite(gap)
        ]
        if len(neighbors) == NEIGHBOR_COUNT:
            ranked.append((sum(other.responded for other in neighbors), customer, neighbors))

    def priority(result):
        responses, customer, _ = result
        purchases = customer.purchases if customer.purchases is not None else -1
        tenure = customer.tenure if customer.tenure is not None else -1
        return -responses, -purchases, -tenure, customer.row

    return sorted(ranked, key=priority)


def number(value):
    return "unknown" if value is None else f"{value:,.0f}"


def describe(customer):
    recency, wine, purchases, tenure = map(number, customer.profile)
    return (f"CSV row {customer.row} "
            f"(days since last purchase {recency}, wine spend {wine}, "
            f"recorded purchases {purchases}, days as a customer {tenure})")


def reasons(customer, typical_purchases, typical_recency):
    reasons = []
    if None not in (customer.purchases, typical_purchases) and customer.purchases < typical_purchases:
        reasons.append(f"fewer recorded purchases than the typical customer ({number(typical_purchases)})")
    if None not in (customer.days_since_purchase, typical_recency) and customer.days_since_purchase > typical_recency:
        reasons.append(f"a longer gap since the last purchase than the typical customer "
                       f"({number(typical_recency)} days)")
    return reasons


def main():
    customers, duplicates = load_customers()
    if len(customers) <= NEIGHBOR_COUNT:
        print("There are too few customers with a known campaign outcome to make recommendations.")
        return

    responses = Counter(customer.responded for customer in customers)
    baseline = responses[True] / len(customers)
    ranked = rank_customers(customers)
    slots = int(len(customers) * BUDGET_SHARE)
    contact = [result for result in ranked if result[0] / NEIGHBOR_COUNT > baseline][:slots]
    contact_rows = {customer.row for _, customer, _ in contact}
    passed_over = [result for result in reversed(ranked)
                   if result[1].row not in contact_rows]
    purchase_counts = [customer.purchases for customer in customers if customer.purchases is not None]
    recencies = [customer.days_since_purchase for customer in customers if customer.days_since_purchase is not None]
    typical_purchases = median(purchase_counts) if purchase_counts else None
    typical_recency = median(recencies) if recencies else None

    print("Campaign shortlist for Sam")
    if duplicates:
        print(f"I counted identical records once, removing {duplicates:,} repeated rows.")
    print(f"Historically, {responses[True]:,} of {len(customers):,} customers responded ({baseline:.1%}).")
    print(f"Assumed budget: up to {slots:,} contacts (10% of the usable records). "
          f"{len(contact):,} qualify for the shortlist.")
    print(f"I compare each customer with {NEIGHBOR_COUNT} other customers using time since last purchase, "
          "wine spend, purchase count and customer tenure.")
    print("I prioritize stronger response histories among similar customers. "
          "More recorded purchases and longer tenure break ties, in that order.")
    print("Tenure shows how long someone has been a customer so far. "
          "The file gives no future retention outcome or separate mail and phone results.")
    print("These examples use historical records. Each customer's own response is left out of their score.")
    if len(ranked) < len(customers):
        print(f"{len(customers) - len(ranked):,} customers had too few comparable records to score.")

    print("\nWho I would skip for this campaign")
    for count, customer, _ in passed_over[:3]:
        print(f"- {describe(customer)}")
        if count / NEIGHBOR_COUNT <= baseline:
            print(f"  Only {count} of {NEIGHBOR_COUNT} similar customers responded ({count / NEIGHBOR_COUNT:.0%}), "
                  f"at or below the overall {baseline:.1%} response rate.")
        else:
            print(f"  {count} of {NEIGHBOR_COUNT} similar customers responded. "
                  "Other customers ranked higher for the available contact slots.")
        history = reasons(customer, typical_purchases, typical_recency)
        if history:
            print(f"  This customer also had {' and '.join(history)}.")
    if not passed_over:
        print("No scored customers fell outside the shortlist.")

    print("\nWho I would contact first, and why")
    for count, customer, neighbors in contact[:3]:
        print(f"- {describe(customer)}")
        print(f"  {count} of {NEIGHBOR_COUNT} similar customers responded ({count / NEIGHBOR_COUNT:.0%}), "
              f"compared with {baseline:.1%} overall.")
        print(f"  Outcomes for the {DISPLAY_COUNT} closest customers, in order of similarity:")
        for other in neighbors[:DISPLAY_COUNT]:
            outcome = "responded" if other.responded else "did not respond"
            print(f"    {describe(other)} — {outcome}")
    if not contact:
        print("No scored customers qualified for the assumed budget and response threshold.")


if __name__ == "__main__":
    main()
