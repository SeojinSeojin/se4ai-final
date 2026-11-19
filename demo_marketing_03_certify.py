"""Compare shopping and campaign response in the retailer's customer data."""

import csv
import math
import random
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "MNTTOTAL": "Total recorded spend",
    "MNTWINES": "Wine spend",
    "NUMDEALSPURCHASES": "Purchases with a deal",
    "NUMWEBPURCHASES": "Web purchases",
    "NUMCATALOGPURCHASES": "Catalog purchases",
    "NUMSTOREPURCHASES": "Store purchases",
}
SHUFFLES = 4999
ALPHA = 0.05


def read_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = [
            (index, name.rstrip("+-"), name[0].isupper())
            for index, name in enumerate(next(reader))
            if not name.endswith("X")
        ]
        for row in reader:
            if row:
                yield {
                    name: None if row[index].strip() in {"?", ""}
                    else float(row[index]) if numeric else row[index].strip()
                    for index, name, numeric in columns
                }


def compare(customers, group, outcome, rng):
    first, second = [], []
    for customer in customers:
        membership = group(customer)
        value = customer[outcome]
        if membership is not None and value is not None:
            (first if membership else second).append(value)
    if not first or not second:
        return None

    # Under the null, group labels are interchangeable at fixed group sizes.
    # Sampling the smaller group gives the same absolute difference in means.
    values = first + second
    total = sum(values)
    size = min(len(first), len(second))
    actual = abs(mean(first) - mean(second))
    extreme = 0
    for _ in range(SHUFFLES):
        sample_total = sum(rng.sample(values, size))
        gap = abs(sample_total / size - (total - sample_total) / (len(values) - size))
        if gap >= actual - 1e-12:
            extreme += 1
    return mean(first), mean(second), len(first), len(second), (extreme + 1) / (SHUFFLES + 1)


def holm_adjust(p_values):
    """Control false positives across the shopping comparisons."""
    adjusted = {}
    previous = 0
    for rank, key in enumerate(sorted(p_values, key=p_values.get)):
        previous = max(previous, min(1, (len(p_values) - rank) * p_values[key]))
        adjusted[key] = previous
    return adjusted


def has_teen(customer):
    teens = customer["TEENHOME"]
    return None if teens is None else teens > 0


def shopping_answer(customers, rng):
    results = {key: compare(customers, has_teen, key, rng) for key in SHOPPING}
    adjusted = holm_adjust({key: result[-1] for key, result in results.items() if result})
    if any(p <= ALPHA for p in adjusted.values()):
        print("Yes. Households with teenagers show differences in how they shop.")
    elif adjusted:
        print("The data don't show a clear difference on the shopping measures checked.")
    else:
        print("There are too few usable records to compare the two groups.")
    print("Averages per customer (with teenagers vs. without teenagers)")
    for key, label in SHOPPING.items():
        result = results[key]
        if result is None:
            print(f"  {label} — insufficient data")
            continue
        first, second, n_first, n_second, _ = result
        signal = "clear difference" if adjusted[key] <= ALPHA else "uncertain difference"
        print(f"  {label} — {first:,.2f} vs. {second:,.2f} "
              f"({n_first:,} vs. {n_second:,} customers, {signal})")


def campaign_answer(customers, rng):
    wine = sorted(row["MNTWINES"] for row in customers if row["MNTWINES"] is not None)
    if not wine:
        print("There are too few wine spending records to compare response rates.")
        return
    cutoff = wine[math.ceil(0.75 * len(wine)) - 1]

    def big_wine_buyer(customer):
        spend = customer["MNTWINES"]
        return None if spend is None else spend >= cutoff

    result = compare(customers, big_wine_buyer, "RESPONSE", rng)
    if result is None:
        print("There are too few usable records to compare campaign response.")
        return
    first, second, n_first, n_second, p_value = result
    if p_value <= ALPHA:
        direction = "more" if first > second else "less"
        answer = "Yes" if first > second else "No"
        print(f"{answer}. Big wine buyers were {direction} likely to respond to the latest campaign.")
    else:
        print("The latest campaign doesn't show a clear difference in response rates.")
    print(f"Big wine buyers spent at least {cutoff:,.0f} on wine "
          "(75th-percentile cutoff, including ties).")
    print(f"Response rate — {first:.1%} of {n_first:,} big wine buyers vs. "
          f"{second:.1%} of {n_second:,} other customers "
          f"({100 * (first - second):+.1f} percentage points).")


def main():
    customers = list(read_customers(DATA))
    rng = random.Random(42)
    print("Do families with teenagers really shop differently?")
    shopping_answer(customers, rng)
    print("\nDo big wine buyers really respond to campaigns more than everyone else?")
    campaign_answer(customers, rng)
    print("\nThese comparisons use past customer records. They do not measure "
          "whether sending more mail or making more calls would increase sales or retention.")
    print("A difference is called clear when it passes a 5% shuffle test, "
          "with an adjustment for checking several shopping measures.")


if __name__ == "__main__":
    main()
