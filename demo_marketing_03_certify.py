"""Compare household shopping and campaign response in the retailer's CSV."""

import csv
import math
from pathlib import Path
from statistics import NormalDist, mean, quantiles, variance


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "MNTTOTAL": "Recorded total spend (currency units)",
    "MNTWINES": "Wine spend (currency units)",
    "NUMDEALSPURCHASES": "Purchases made with a deal",
    "NUMWEBPURCHASES": "Online purchases",
    "NUMCATALOGPURCHASES": "Catalog purchases",
    "NUMSTOREPURCHASES": "In-store purchases",
}
CAMPAIGNS = {
    "RESPONSE": "Accepted the latest campaign",
    "ACCEPTEDCMPOVERALL": "Accepted at least one earlier campaign",
}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = [
            (index, header.rstrip("+-"), header[0].isupper())
            for index, header in enumerate(next(reader))
            if not header.endswith("X")
        ]
        for row in reader:
            if row:
                yield {
                    name: float(row[index]) if numeric else row[index]
                    for index, name, numeric in columns
                    if row[index] != "?"
                }


def compare(groups, metrics, *, rates=False):
    """Print mean differences and Bonferroni-adjusted normal intervals."""
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(metrics)))
    directions = {}
    for field, label in metrics.items():
        samples = [
            [
                (100.0 * (row[field] > 0) if rates else row[field])
                for row in group
                if field in row
            ]
            for group in groups
        ]
        if any(len(sample) < 2 for sample in samples):
            print(f"  {label} — too few recorded values to compare.")
            continue
        first, second = map(mean, samples)
        gap = first - second
        margin = critical * math.sqrt(
            sum(variance(sample) / len(sample) for sample in samples)
        )
        lower, upper = gap - margin, gap + margin
        directions[field] = int(lower > 0) - int(upper < 0)
        suffix = "%" if rates else ""
        unit = " percentage points" if rates else ""
        print(
            f"  {label} — {first:.1f}{suffix} vs {second:.1f}{suffix} "
            f"(gap {gap:+.1f}{unit}, interval {lower:+.1f} to {upper:+.1f})"
            f" [n={len(samples[0]):,} vs {len(samples[1]):,}]"
        )
    return directions


def main():
    customers = list(load_customers())
    print(f"Retail customer analysis ({len(customers):,} records)")
    print("The ranges show approximate 95% confidence across the comparisons")
    print("within each question. A range crossing zero leaves the direction uncertain.")
    print("Missing values are skipped for the comparison that needs them.")

    teen_groups = ([], [])
    for row in customers:
        if "TEENHOME" in row:
            teen_groups[int(row["TEENHOME"] == 0)].append(row)

    print("\n1. Do households with teenagers shop differently?")
    print("Households with teens are shown first, then households without teens.")
    shopping_differences = sum(bool(direction) for direction in compare(teen_groups, SHOPPING).values())
    if shopping_differences:
        print(f"Yes. {shopping_differences} of {len(SHOPPING)} shopping measures show a clear difference.")
    else:
        print("The data do not establish a clear difference on these shopping measures.")

    wine_groups = ([], [])
    known_wine = [row for row in customers if "MNTWINES" in row]
    if len(known_wine) < 2:
        print("\n2. Too few wine spending records to compare campaign response.")
        return
    cutoff = quantiles([row["MNTWINES"] for row in known_wine], n=4, method="inclusive")[2]
    for row in known_wine:
        wine_groups[int(row["MNTWINES"] < cutoff)].append(row)

    print("\n2. Do big wine buyers respond to campaigns more often?")
    print(f"Big wine buyers spent at least {cutoff:,.1f} recorded currency units,")
    print("the cutoff for the top quarter, including any ties. They are shown first.")
    response_directions = compare(wine_groups, CAMPAIGNS, rates=True)
    if all(response_directions.get(field) == 1 for field in CAMPAIGNS):
        print("Yes. Big wine buyers accepted the latest campaign and earlier campaigns more often.")
    elif response_directions.get("RESPONSE") == 1:
        print("Yes for the latest campaign. The earlier results do not show the same clear lift.")
    else:
        print("The latest campaign does not show a clear advantage for big wine buyers.")

    print("\nThese are historical group comparisons. They cannot tell us how many")
    print("extra sales or retained customers a new mailing or phone call would produce.")


if __name__ == "__main__":
    main()
