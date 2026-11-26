"""Compare three ways to spend the same outreach budget."""

import csv
import math
import random
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import fmean, median, pstdev

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
SPEND = "MNTTOTAL"
PAST_YES = "ACCEPTEDCMPOVERALL"
TENURE = "CUSTOMER_DAYS+"
FEATURES = (
    "INCOME", "RECENCY", SPEND, PAST_YES, TENURE, "KIDHOME", "TEENHOME",
    "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+",
)
LOG_FEATURES = {"INCOME", SPEND}


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            customer = {}
            for name, raw in row.items():
                if name.endswith("X"):
                    continue
                raw = raw.strip()
                if raw in {"", "?"}:
                    customer[name] = None
                elif name[0].isupper():
                    customer[name] = float(raw)
                else:
                    customer[name] = raw
            yield customer


def feature_value(customer, name):
    value = customer[name]
    if value is not None and name in LOG_FEATURES:
        return math.copysign(math.log1p(abs(value)), value)
    return value


def fit_response_score(training):
    # Learn missing-value fills and feature scales from training customers only.
    scales = []
    for name in FEATURES:
        known = [value for row in training
                 if (value := feature_value(row, name)) is not None]
        fill = median(known) if known else 0
        scales.append((name, fill, pstdev(known) or 1 if known else 1))

    def encode(customer):
        values = [1.0]
        for name, fill, scale in scales:
            value = feature_value(customer, name)
            values.append(0.0 if value is None else (value - fill) / scale)
        return values

    examples = [(encode(row), row[RESPONSE]) for row in training]
    weights = [0.0] * (len(FEATURES) + 1)
    for _ in range(300):
        gradient = [0.0] * len(weights)
        for values, response in examples:
            score = sum(weight * value for weight, value in zip(weights, values))
            probability = 1 / (1 + math.exp(-max(-35, min(35, score))))
            error = probability - response
            for index, value in enumerate(values):
                gradient[index] += error * value
        for index, change in enumerate(gradient):
            penalty = 0.02 * weights[index] if index else 0
            weights[index] -= 0.3 * (change / len(examples) + penalty)

    def score(customer):
        return sum(weight * value for weight, value in zip(weights, encode(customer)))

    return score


def activity_score(candidates):
    """Give historical spending and past acceptances equal percentile weight."""
    distributions = {
        name: sorted(row[name] for row in candidates if row[name] is not None)
        for name in (SPEND, PAST_YES)
    }

    def score(customer):
        percentiles = []
        for name, values in distributions.items():
            value = customer[name]
            percentile = 0.5
            if value is not None:
                percentile = (bisect_left(values, value) + bisect_right(values, value))
                percentile /= 2 * len(values)
            percentiles.append(percentile)
        return fmean(percentiles)

    return score


def average(candidates, name):
    recorded = [row[name] for row in candidates if row[name] is not None]
    return f"{fmean(recorded):,.0f}" if recorded else "unavailable"


def compare(advice, baseline, label):
    difference = advice - baseline
    if difference:
        verdict = "Yes" if difference > 0 else "No"
        direction = "more" if difference > 0 else "fewer"
        print(f"{verdict}. The response score found {abs(difference)} {direction} "
              f"responders than {label} with the same number of contacts.")
    else:
        print(f"No. The response score and {label} found the same number of responders.")


def main():
    customers = [row for row in read_customers() if row[RESPONSE] in (0, 1)]
    random.Random(42).shuffle(customers)
    cutoff = len(customers) * 7 // 10
    training, candidates = customers[:cutoff], customers[cutoff:]
    if not training or not candidates:
        print("There are too few customer records with a known campaign outcome.")
        return
    budget = max(1, len(candidates) // 10)

    def income_score(customer):
        income = customer["INCOME"]
        return income if income is not None else -math.inf

    strategies = (
        ("Richest customers", income_score),
        ("Highest spending and most past yeses", activity_score(candidates)),
        ("Response score", fit_response_score(training)),
    )
    print("Which customers should Sam contact?")
    print(f"We used {len(training):,} customer records to learn what predicts a yes. "
          f"We then ranked {len(candidates):,} separate customers and counted "
          f"actual yeses to the recorded campaign among the first {budget} on each list "
          "(about 10%).")
    print("The current rule gives equal weight to spending rank and past-yes rank.")
    print()
    counts = []
    for label, score in strategies:
        shortlist = sorted(candidates, key=score, reverse=True)[:budget]
        count = int(sum(row[RESPONSE] for row in shortlist))
        counts.append(count)
        print(f"{label}: {count}/{budget} said yes ({count / budget:.1%}). "
              f"Average past spending {average(shortlist, SPEND)} and "
              f"average customer tenure {average(shortlist, TENURE)} days.")
    richest, current, advice = counts
    print("\n1. Is this better than contacting the richest customers?")
    compare(advice, richest, "the richest-customer rule")
    print("\n2. Does this beat the current spending-and-past-yes rule?")
    compare(advice, current, "the current rule")
    print("\nThese results measure who said yes in a past campaign. "
          "Spending and tenure describe customer history. "
          "Future purchases, retention, and the added effect of contacting someone "
          "would need to be measured in a new campaign.")


if __name__ == "__main__":
    main()
