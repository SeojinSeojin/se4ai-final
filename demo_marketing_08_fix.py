"""Find the closest observed comparison customer for each target customer."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
PROFILE = {
    "AGE": ("age", "years"),
    "INCOME": ("reported income", "income units"),
    "KIDHOME": ("children at home", ""),
    "TEENHOME": ("teenagers at home", ""),
    "CUSTOMER_DAYS+": ("time as a customer", "days"),
    "purchase_count": ("recorded purchases", ""),
}
RECENCY = ("days since last purchase", "days")


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for record in csv.DictReader(source):
            customer = {}
            for name, value in record.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                customer[name] = (
                    None if value in {"?", ""}
                    else float(value) if name[0].isupper()
                    else value
                )
            counts = [customer[name] for name in CHANNELS]
            customer["purchase_count"] = (
                sum(counts) if all(count is not None and count >= 0 for count in counts)
                else None
            )
            yield customer


def deal_group(customer):
    total = customer["purchase_count"]
    deals = customer["NUMDEALSPURCHASES+"]
    if total is None or total <= 0 or deals is None or not 0 <= deals <= total:
        return None
    if 2 * deals > total:
        return "discount"
    if 2 * deals < total:
        return "full price"
    return None


def match_customers(targets, comparisons, fields):
    # Scale each numeric gap to the observed range so units do not set the weights.
    scales = {}
    for key in fields:
        values = [row[key] for row in targets + comparisons if row[key] is not None]
        if values and min(values) != max(values):
            scales[key] = max(values) - min(values)

    def distance(left, right):
        gaps = [
            abs(left[key] - right[key]) / scale
            if left[key] is not None and right[key] is not None else 1
            for key, scale in scales.items()
        ]
        return sum(gaps) / len(gaps) if gaps else 0

    pairs = []
    for target in targets:
        comparison = min(comparisons, key=lambda row: distance(target, row))
        pairs.append((distance(target, comparison), target, comparison))
    return pairs, scales


def display(value, unit):
    number = f"{value:,.2f}".rstrip("0").rstrip(".")
    return f"{number} {unit}" if unit else number


def report(title, definition, targets, comparisons, fields, outcome):
    print(f"\n{title}\n{definition}")
    print(f"Compared {len(targets):,} target customers with {len(comparisons):,} eligible peers.")
    if not targets or not comparisons:
        print("There are too few eligible customers to make this comparison.")
        return

    pairs, scales = match_customers(targets, comparisons, fields)
    score, target, peer = min(pairs, key=lambda pair: pair[0])
    print(f"Closest pair — {outcome(target, peer)}")
    for key, (label, unit) in fields.items():
        a, b = target[key], peer[key]
        if a is None or b is None:
            print(f"  {label.capitalize()} was missing for at least one customer.")
        elif a != b:
            print(f"  {label.capitalize()} was {display(a, unit)} for the target and "
                  f"{display(b, unit)} for the peer.")
    if all(target[key] is not None and target[key] == peer[key] for key in fields):
        print("  The two customers had identical values on every matching field.")
    print(f"  Their average gap was {score:.2%} of the matching fields’ observed ranges.")

    typical = []
    for key, scale in scales.items():
        gaps = [abs(a[key] - b[key]) for _, a, b in pairs
                if a[key] is not None and b[key] is not None]
        if gaps:
            gap = median(gaps)
            typical.append((gap / scale, key, gap))
    # Report the largest typical gaps to show where the closest pair is unusual.
    typical.sort(reverse=True)
    summary = [f"{fields[key][0]} by {display(gap, fields[key][1])}"
               for _, key, gap in typical[:3] if gap]
    if summary:
        print("Largest typical gaps across all nearest matches were " + ", ".join(summary) + ".")


def campaign_outcome(target, peer):
    return (
        f"Both were past 60 days ({target['RECENCY']:g} and {peer['RECENCY']:g} days). "
        "Only the peer accepted the latest offer."
    )


def discount_outcome(target, peer):
    def count(customer):
        return f"{customer['NUMDEALSPURCHASES+']:g} of {customer['purchase_count']:g}"

    return f"The target bought {count(target)} on deal and the peer bought {count(peer)} on deal."


def main():
    customers = list(load_customers())
    inactive = [row for row in customers
                if row["RECENCY"] is not None and row["RECENCY"] > 60]
    print("Each target is paired with its closest eligible peer. A peer can be reused.")
    print("Matching weights each field equally after scaling to its observed range.")
    report(
        "1. Customers who last bought more than 60 days ago",
        "Both groups were past 60 days. The comparison group accepted the latest offer.",
        [row for row in inactive if row["RESPONSE+"] == 0],
        [row for row in inactive if row["RESPONSE+"] == 1],
        {**PROFILE, "RECENCY": RECENCY},
        campaign_outcome,
    )
    report(
        "2. Customers who mostly buy on discount",
        "Mostly means more than half of recorded purchases. Full price means purchases "
        "not recorded as deals. Purchase totals add web, catalog and store counts.",
        [row for row in customers if deal_group(row) == "discount"],
        [row for row in customers if deal_group(row) == "full price"],
        {**PROFILE, "RECENCY": RECENCY},
        discount_outcome,
    )


if __name__ == "__main__":
    main()
