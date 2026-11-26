"""Compare shopping patterns and campaign response in the retailer's data."""

import csv
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist, mean, variance


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "MNTTOTAL": "Total recorded spending",
    "NUMDEALSPURCHASES": "Purchases using deals",
    "NUMWEBPURCHASES": "Online purchases",
    "NUMCATALOGPURCHASES": "Catalog purchases",
    "NUMSTOREPURCHASES": "In-store purchases",
}
CAMPAIGNS = {
    "RESPONSE": "Latest campaign",
    "ACCEPTEDCMPOVERALL": "At least one earlier campaign",
}


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        headers = next(reader)
        columns = [
            (index, header.rstrip("+-"))
            for index, header in enumerate(headers)
            if header[0].isupper() and not header.endswith("X")
        ]
        return [
            {
                name: None if row[index] == "?" else float(row[index])
                for index, name in columns
            }
            for row in reader
        ]


def compare(groups, column, critical_value, *, response=False):
    samples = [
        [row[column] for row in group if row[column] is not None]
        for group in groups
    ]
    if response:
        samples = [[100 * (value > 0) for value in sample] for sample in samples]
    if any(len(sample) < 2 for sample in samples):
        print("  Too few recorded values to compare.")
        return None

    first, second = map(mean, samples)
    difference = first - second
    margin = critical_value * sqrt(
        sum(variance(sample) / len(sample) for sample in samples)
    )
    rate = "%" if response else ""
    unit = " percentage points" if response else ""
    print(
        f"  {first:,.1f}{rate} vs {second:,.1f}{rate} "
        f"(samples {len(samples[0]):,} and {len(samples[1]):,}). "
        f"Gap {difference:+,.1f}{unit} "
        f"(range {difference - margin:+,.1f} to {difference + margin:+,.1f})."
    )
    if difference > margin:
        return 1
    if difference < -margin:
        return -1
    return 0


def main():
    customers = read_customers()
    # Bonferroni adjustment gives approximately 95% simultaneous coverage
    # across the comparisons for each question, assuming independent records.
    normal = NormalDist()

    print("Do households with teenagers shop differently?")
    known_teens = [row for row in customers if row["TEENHOME"] is not None]
    teen_groups = (
        [row for row in known_teens if row["TEENHOME"] > 0],
        [row for row in known_teens if row["TEENHOME"] == 0],
    )
    print("Per-customer averages for households with teens vs all households without teens.")
    shopping_critical = normal.inv_cdf(1 - 0.05 / (2 * len(SHOPPING)))
    findings = []
    unclear = []
    for column, label in SHOPPING.items():
        print(f" {label}")
        result = compare(teen_groups, column, shopping_critical)
        if result:
            direction = "higher" if result > 0 else "lower"
            verb = "was" if column == "MNTTOTAL" else "were"
            findings.append(f"{label.lower()} {verb} {direction}")
        elif result == 0:
            unclear.append(label.lower())
    if findings:
        print(" Yes. Households with teens showed several shopping differences.")
        print(" Among households with teens, " + ", ".join(findings[:-1])
              + (", and " if len(findings) > 1 else "") + findings[-1] + ".")
        if unclear:
            print(" The data show no clear difference in " + ", ".join(unclear) + ".")
    else:
        print(" The data do not show a clear difference on these measures.")

    print("\nDo big wine buyers respond more often?")
    known_wine = [row for row in customers if row["MNTWINES"] is not None]
    if not known_wine:
        print(" Wine spending is missing for every customer.")
        return
    spending = sorted(row["MNTWINES"] for row in known_wine)
    cutoff = spending[ceil(0.75 * len(spending)) - 1]
    wine_groups = (
        [row for row in known_wine if row["MNTWINES"] >= cutoff],
        [row for row in known_wine if row["MNTWINES"] < cutoff],
    )
    print(f" Big wine buyers spent at least {cutoff:,.0f} in recorded wine spending "
          "(the 75th-percentile cutoff, including ties).")
    print(" Response rates for big wine buyers vs all other customers with recorded wine spending.")
    campaign_critical = normal.inv_cdf(1 - 0.05 / (2 * len(CAMPAIGNS)))
    results = []
    for column, label in CAMPAIGNS.items():
        print(f" {label}")
        results.append(compare(wine_groups, column, campaign_critical, response=True))
    if all(result == 1 for result in results):
        print(" Yes. Big wine buyers responded more often to the latest campaign "
              "and were more likely to have accepted an earlier campaign.")
    else:
        for label, result in zip(CAMPAIGNS.values(), results):
            finding = {
                1: "Big wine buyers responded more often.",
                -1: "Big wine buyers responded less often.",
                0: "The data do not show a clear difference.",
                None: "There are too few responses to tell.",
            }
            print(f" {label} — {finding[result]}")

    print("\nRanges show statistical uncertainty in each gap, adjusted for the "
          "number of comparisons per question (approximately 95% confidence).")
    print("These are historical comparisons. They do not measure what an extra mailing "
          "or phone call would achieve.")


if __name__ == "__main__":
    main()
