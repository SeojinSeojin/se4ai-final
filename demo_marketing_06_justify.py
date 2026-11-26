"""Prioritize a limited contact list using outcomes from similar customer records."""

import argparse
import csv
import heapq
import math
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
NEIGHBORS = 15
FEATURES = {
    "RECENCY": "days since last purchase",
    "MNTWINES": "wine spend",
    "MNTFRUITS": "fruit spend",
    "MNTMEATPRODUCTS": "meat spend",
    "MNTFISHPRODUCTS": "fish spend",
    "MNTSWEETPRODUCTS": "sweets spend",
    "MNTGOLDPRODS": "gold product spend",
}
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
WEIGHTS = {
    "campaign response": 0.50,
    "purchase activity": 0.30,
    "time as a customer": 0.15,
    "low complaint rate": 0.05,
}


def read_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames or [] if not name.endswith("X")]
        return {
            line: {
                name: (
                    None if raw == "?" else float(raw) if name[0].isupper() else raw
                )
                for name in columns
                for raw in (record[name].strip(),)
            }
            for line, record in enumerate(reader, start=2)
        }


def scale(values):
    known = [value for value in values.values() if value is not None]
    low, high = (min(known), max(known)) if known else (0, 0)
    return {
        key: (
            None if value is None else
            0.5 if high == low else
            (value - low) / (high - low)
        )
        for key, value in values.items()
    }


def distance(left, right):
    return sum(
        1.0 if a is None or b is None else abs(a - b)
        for a, b in zip(left, right)
    )


def average_known(values):
    known = [value for value in values if value is not None]
    return mean(known) if known else None


def rank_customers(customers):
    feature_columns = [
        scale({line: row[name] for line, row in customers.items()})
        for name in FEATURES
    ]
    profiles = {
        line: tuple(column[line] for column in feature_columns)
        for line in customers
    }
    total_purchases = {
        line: sum(row[name] for name in PURCHASES)
        if all(row[name] is not None for name in PURCHASES) else None
        for line, row in customers.items()
    }
    outcomes = {
        "campaign response": {
            line: row["RESPONSE+"] for line, row in customers.items()
        },
        "purchase activity": scale(total_purchases),
        "time as a customer": scale({
            line: row["CUSTOMER_DAYS+"] for line, row in customers.items()
        }),
        "low complaint rate": {
            line: None if row["COMPLAIN-"] is None else 1 - row["COMPLAIN-"]
            for line, row in customers.items()
        },
    }

    ranked = []
    for line, profile in profiles.items():
        matches = heapq.nsmallest(
            NEIGHBORS,
            ((distance(profile, other_profile), other)
             for other, other_profile in profiles.items() if other != line),
        )
        neighbors = [other for _, other in matches]
        estimates = {
            label: average_known(column[other] for other in neighbors)
            for label, column in outcomes.items()
        }
        score = sum(
            weight * (estimates[label] if estimates[label] is not None else 0.5)
            for label, weight in WEIGHTS.items()
        )
        ranked.append((score, line, neighbors, estimates))
    return sorted(ranked, key=lambda entry: (-entry[0], entry[1]))


def response_summary(neighbors, customers):
    responses = [customers[line]["RESPONSE+"] for line in neighbors]
    known = [response for response in responses if response is not None]
    if not known:
        return "No similar customers have a recorded campaign response."
    return (
        f"{known.count(1)} of {len(known)} similar customers with a recorded "
        "outcome responded to the campaign."
    )


def describe_match(customer, match_line, match):
    comparable = [
        f"{label} {customer[name]:g} vs {match[name]:g}"
        for name, label in FEATURES.items()
        if customer[name] is not None and match[name] is not None
    ]
    response = {0: "did not respond", 1: "responded"}.get(
        match["RESPONSE+"], "response unknown"
    )
    comparison = ", ".join(comparable) or "no shared recorded shopping measures"
    return f"    CSV line {match_line} {response} ({comparison})."


def explain_skip(entry, cutoff):
    score, _, _, estimates = entry
    cutoff_score, cutoff_line, _, cutoff_estimates = cutoff
    reasons = {
        "campaign response": "similar shoppers responded less often",
        "purchase activity": "similar shoppers made fewer purchases",
        "time as a customer": "similar shoppers had been customers for less time",
        "low complaint rate": "similar shoppers complained more often",
    }
    gaps = []
    for label, weight in WEIGHTS.items():
        estimate, cutoff_estimate = estimates[label], cutoff_estimates[label]
        if estimate is not None and cutoff_estimate is not None:
            gap = weight * (cutoff_estimate - estimate)
            if gap > 0:
                gaps.append((gap, reasons[label]))
    if score == cutoff_score:
        return "The last budget slot went to an earlier CSV line with the same score."
    if gaps:
        gaps.sort(reverse=True)
        explanation = " and ".join(reason for _, reason in gaps[:2])
        return f"Compared with the last customer we can afford to contact (line {cutoff_line}), {explanation}."
    return "The combined score fell below the budget cutoff, with some outcomes unavailable."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, help="number of customers you can contact")
    parser.add_argument("--all", action="store_true", help="show every decision")
    args = parser.parse_args()
    customers = read_customers(DATA)
    budget = args.budget if args.budget is not None else math.ceil(len(customers) * 0.10)
    if not 1 <= budget <= len(customers):
        parser.error(f"--budget must be between 1 and {len(customers)}")

    ranked = rank_customers(customers)
    contact, skip = ranked[:budget], ranked[budget:]
    print("Sam's mail and phone shortlist")
    print(f"Contact {len(contact):,} of {len(ranked):,} customers. "
          f"Skip {len(skip):,} for this round.")
    if args.budget is None:
        print("Assumed budget: enough to contact 10% of customers, rounded up.")
    print("Customer references are CSV line numbers, counting the header as line 1.")
    print("We compare each customer with up to 15 other shoppers using spending "
          "by product and days since their last purchase.")
    print("The ranking gives campaign response 50% of the weight, purchases "
          "across web, catalog and stores 30%, customer tenure 15%, and "
          "a low complaint rate 5%.")
    print("Tenure is a rough signal for staying. Past responses do not tell us "
          "how many extra sales a new call or mailing would cause.")
    if not args.all:
        print("Showing up to five examples per decision. Use --all for the full list "
              "or --budget N to set the number of contacts.")

    print("\nWho to contact")
    for _, line, neighbors, _ in (contact if args.all else contact[:5]):
        print(f"  Contact CSV line {line}. {response_summary(neighbors, customers)}")
        for match in neighbors[:3]:
            print(describe_match(customers[line], match, customers[match]))

    if skip:
        print("\nWho to skip this round")
        for entry in (skip if args.all else skip[-5:][::-1]):
            _, line, neighbors, _ = entry
            print(f"  Skip CSV line {line}. {explain_skip(entry, contact[-1])}")
            print(f"    {response_summary(neighbors, customers)}")


if __name__ == "__main__":
    main()
