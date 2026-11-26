"""Compare grocery customers with the closest observed peers in the CSV."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
PROFILE = {
    "AGE": "age",
    "INCOME": "income",
    "KIDHOME": "children at home",
    "TEENHOME": "teens at home",
    "CUSTOMER_DAYS+": "days as a customer",
    "RECENCY": "days since last purchase",
    "PURCHASES": "total purchases",
}


def load_customers(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        customers = []
        for raw in reader:
            row = {}
            for name, value in raw.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                row[name] = (
                    None if value in {"", "?"}
                    else float(value) if name[0].isupper()
                    else value
                )
            channel_counts = [row[name] for name in CHANNELS]
            row["PURCHASES"] = (
                sum(channel_counts)
                if all(count is not None for count in channel_counts) else None
            )
            deals, purchases = row["NUMDEALSPURCHASES+"], row["PURCHASES"]
            row["deal_share"] = (
                deals / purchases
                if deals is not None and purchases and 0 <= deals <= purchases
                else None
            )
            customers.append(row)
    return customers


def profile_ranges(customers):
    ranges = {}
    for name in PROFILE:
        values = {row[name] for row in customers if row[name] is not None}
        if len(values) > 1:
            ranges[name] = max(values) - min(values)
    return ranges


def distance(left, right, ranges):
    total = 0
    for name, span in ranges.items():
        a, b = left[name], right[name]
        total += 1 if a is None or b is None else abs(a - b) / span
    return total / len(ranges) if ranges else 0


def peer_comparison(targets, peers, ranges):
    pairs = []
    for customer in targets:
        score, _, peer = min(
            (distance(customer, candidate, ranges), index, candidate)
            for index, candidate in enumerate(peers)
        )
        pairs.append((score, customer, peer))
    return pairs


def report(title, targets, peers, ranges, first_label, second_label, measures):
    print(f"\n{title}")
    print(f"Compared {len(targets):,} {first_label} with {len(peers):,} possible peers.")
    if not targets or not peers:
        print("There are too few customers to make this comparison.")
        return

    pairs = peer_comparison(targets, peers, ranges)
    print(f"Typical gap within matched pairs ({first_label} minus {second_label}):")
    for name, label, scale, gap_unit, value_unit in measures:
        differences = [
            scale * (customer[name] - peer[name])
            for _, customer, peer in pairs
            if customer[name] is not None and peer[name] is not None
        ]
        if differences:
            gap = median(differences)
            display = f"{gap:+.2f}".rstrip("0").rstrip(".") if gap else "0"
            print(f"  {label}: {display}{gap_unit} ({len(differences):,} pairs)")

    score, customer, peer = min(pairs, key=lambda pair: pair[0])
    if score == 0:
        print("The closest pair matches exactly on all factors used to find peers.")
    print(f"Closest example, in the same order ({first_label} / {second_label}):")
    for name, label in PROFILE.items():
        a, b = customer[name], peer[name]
        if a is not None and b is not None:
            print(f"  {label.capitalize()}: {a:,.0f} / {b:,.0f}")
    for name, label, scale, gap_unit, value_unit in measures:
        a, b = customer[name], peer[name]
        if a is not None and b is not None:
            print(f"  {label}: {scale * a:,.1f}{value_unit} / {scale * b:,.1f}{value_unit}")


def main():
    customers = load_customers(DATA)
    ranges = profile_ranges(customers)
    print("Each customer is compared with their closest peer by age, income,")
    print("children and teens at home, customer tenure, recency, and purchase count.")
    print("Each factor gets equal weight after adjusting for its range.")
    print("A peer can be used more than once. The gaps describe past behavior.")

    inactive = [row for row in customers if row["RECENCY"] is not None
                and row["RECENCY"] > 60]
    report(
        "1. Who still responds after more than 60 days without a purchase?",
        [row for row in inactive if row["RESPONSE+"] == 0],
        [row for row in inactive if row["RESPONSE+"] == 1],
        ranges, "nonresponders", "responders",
        [("ACCEPTEDCMPOVERALL", "Earlier campaigns accepted", 1, "", ""),
         ("MNTTOTAL", "Recorded total spending", 1, " spending units", "")],
    )

    print("\nDeal share is deal purchases divided by web, catalog, and store purchases.")
    print("We treat purchases without a recorded deal as full price. We leave out")
    print("50/50 splits, zero purchases, and missing or inconsistent counts.")
    priced = [row for row in customers if row["deal_share"] is not None]
    report(
        "2. What separates mostly discount buyers from mostly full-price buyers?",
        [row for row in priced if row["deal_share"] > 0.5],
        [row for row in priced if row["deal_share"] < 0.5],
        ranges, "mostly discount buyers", "mostly full-price buyers",
        [("deal_share", "Share of purchases on a deal", 100, " percentage points", "%"),
         ("MNTTOTAL", "Recorded total spending", 1, " spending units", "")],
    )


if __name__ == "__main__":
    main()
