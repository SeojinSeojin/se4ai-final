"""Compare shopping and campaign response in the marketing customer file."""

import csv
from math import ceil, isfinite, sqrt
from pathlib import Path
from statistics import NormalDist, mean, variance


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = (
    ("In-store purchases", "NUMSTOREPURCHASES+"),
    ("Web purchases", "NUMWEBPURCHASES+"),
    ("Catalog purchases", "NUMCATALOGPURCHASES+"),
    ("Purchases made with a deal", "NUMDEALSPURCHASES+"),
    ("Total recorded spend", "MNTTOTAL"),
)
PAST_CAMPAIGNS = ("ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
                  "ACCEPTEDCMP4", "ACCEPTEDCMP5")


def read_customers():
    """Keep usable MOOT columns, interpreting '?' as missing."""
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            customer = {}
            for name, raw in row.items():
                if not name or name.endswith("X"):
                    continue
                value = (raw or "").strip()
                if value in ("?", ""):
                    continue
                if name[0].isupper():
                    value = float(value)
                    if not isfinite(value):
                        continue
                customer[name] = value
            yield customer


def values(customers, column):
    return [customer[column] for customer in customers if column in customer]


def past_response(customer):
    responses = [customer.get(column) for column in PAST_CAMPAIGNS]
    if 1 in responses:
        return 1
    if all(response == 0 for response in responses):
        return 0
    return None


def compare(label, first, second, comparisons, percentage=False):
    """Report a difference and a large-sample, Bonferroni-adjusted interval."""
    if min(len(first), len(second)) < 2:
        print(f"  {label}: Too few recorded observations to compare.")
        return None
    scale = 100 if percentage else 1
    first_mean, second_mean = mean(first) * scale, mean(second) * scale
    difference = first_mean - second_mean
    standard_error = sqrt(variance(first) / len(first) + variance(second) / len(second))
    margin = NormalDist().inv_cdf(1 - 0.05 / (2 * comparisons)) * standard_error * scale
    low, high = difference - margin, difference + margin
    unit = "%" if percentage else ""
    gap_unit = " percentage points" if percentage else ""
    print(f"  {label}: {first_mean:.1f}{unit} vs {second_mean:.1f}{unit} "
          f"(gap {difference:+.1f}{gap_unit}, range {low:+.1f} to {high:+.1f}, "
          f"{len(first):,} vs {len(second):,} records)")
    return 1 if low > 0 else -1 if high < 0 else 0


def shopping_answer(customers):
    teens = [row for row in customers if row.get("TEENHOME", 0) > 0]
    younger_only = [row for row in customers
                    if row.get("TEENHOME") == 0 and row.get("KIDHOME", 0) > 0]
    print("Do families with teenagers shop differently?")
    print("  Families with at least one teen come first, followed by families with only younger children.")
    results = []
    for label, column in SHOPPING:
        direction = compare(label, values(teens, column), values(younger_only, column),
                            len(SHOPPING))
        if direction:
            results.append(f"{label.lower()} {'higher' if direction == 1 else 'lower'}")
    if results:
        print("  Yes, clear differences in this file: " + ", ".join(results) + ".")
    else:
        print("  These records do not establish a clear shopping difference.")


def campaign_answer(customers):
    print("\nDo big wine buyers respond to campaigns more than everyone else?")
    spenders = [row for row in customers if "MNTWINES" in row]
    if not spenders:
        print("  Wine spend is missing, so the groups cannot be compared.")
        return
    spending = sorted(values(spenders, "MNTWINES"))
    cutoff = spending[ceil(0.75 * len(spending)) - 1]
    big = [row for row in spenders if row["MNTWINES"] >= cutoff]
    rest = [row for row in spenders if row["MNTWINES"] < cutoff]
    print(f"  Big wine buyers come first ({len(big):,} customers who spent {cutoff:g} "
          f"or more on wine, roughly the top quarter).")
    latest = compare("Accepted the latest campaign", values(big, "RESPONSE+"),
                     values(rest, "RESPONSE+"), 2, percentage=True)
    prior = compare("Accepted at least one of five earlier campaigns",
                    [answer for row in big if (answer := past_response(row)) is not None],
                    [answer for row in rest if (answer := past_response(row)) is not None],
                    2, percentage=True)
    if latest == prior == 1:
        print("  Yes, they accepted the latest offer and earlier offers at higher rates.")
    else:
        for label, result in (("Latest campaign", latest), ("Earlier campaigns", prior)):
            wording = {1: "higher acceptance among big wine buyers",
                       -1: "lower acceptance among big wine buyers",
                       0: "no clear difference", None: "too little data"}
            print(f"  {label}: {wording[result]}.")


def main():
    customers = list(read_customers())
    shopping_answer(customers)
    campaign_answer(customers)
    print("\nRanges show the uncertainty around each gap, with 95% confidence across "
          "the comparisons within each question. Missing values are left out of the "
          "comparisons that need them.")
    print("These are historical comparisons. A randomized mail or phone test can show "
          "how many extra responses the spending would generate.")


if __name__ == "__main__":
    main()
