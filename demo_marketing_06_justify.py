"""Explain a small contact shortlist using historical customer records."""

import csv
import random
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
OFFER_COLUMNS = tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))
PURCHASE_COLUMNS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
RESPONSE = "RESPONSE+"
PEER_COUNT = 30
EXAMPLES = 5


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as file:
        for record, row in enumerate(csv.DictReader(file), start=1):
            values = {}
            for header, raw in row.items():
                if header.endswith("X"):
                    continue
                raw = raw.strip()
                values[header] = (
                    None if raw in ("", "?")
                    else float(raw) if header[0].isupper()
                    else raw
                )
            yield record, values


def total(values, columns):
    parts = [values[column] for column in columns]
    return None if None in parts else sum(parts)


def profile(values):
    return (
        values["RECENCY"],
        total(values, PURCHASE_COLUMNS),
        total(values, OFFER_COLUMNS),
        values["CUSTOMER_DAYS+"],
    )


def show_profile(features):
    recency, purchases, offers, tenure = features
    return (
        f"last purchase {recency:g} {'day' if recency == 1 else 'days'} ago, "
        f"{purchases:g} web/catalog/store purchases, "
        f"{offers:g} earlier offers accepted, customer for {tenure:g} days"
    )


def distance(first, second, scales):
    return sum(abs(a - b) / scale for a, b, scale in zip(first, second, scales))


def main():
    records = []
    incomplete = 0
    for record, values in read_customers():
        features = profile(values)
        if None in features:
            incomplete += 1
            continue
        records.append((record, features, values[RESPONSE]))

    random.Random(42).shuffle(records)
    cutoff = len(records) * 4 // 5
    history = [row for row in records[:cutoff] if row[2] in (0, 1)]
    candidates = records[cutoff:]
    if not history or len(candidates) < 2:
        print("There are too few complete customer records to compare.")
        return

    scales = [
        max(column) - min(column) or 1
        for column in zip(*(features for _, features, _ in history))
    ]
    typical = tuple(
        median(column) for column in zip(*(features for _, features, _ in history))
    )
    baseline = sum(response for _, _, response in history) / len(history)
    ranked = []
    for record, features, _ in candidates:
        peers = sorted(
            history, key=lambda row: (distance(features, row[1], scales), row[0])
        )[:PEER_COUNT]
        accepted = int(sum(response for _, _, response in peers))
        ranked.append((accepted, record, features, peers))

    # Favor customers who shop more often, bought recently, and have longer tenure
    # when their peers accepted the same number of offers.
    ranked.sort(key=lambda row: (-row[0], -row[2][1], row[2][0], -row[2][3], row[1]))
    example_count = min(EXAMPLES, len(ranked) // 2)

    print("Where to spend the next round of mail and phone outreach")
    print(f"Compared {len(candidates):,} candidates against {len(history):,} "
          f"historical records. Across that history, {baseline:.1%} accepted the offer.")
    print("Customer numbers are CSV record numbers, starting at 1 after the header.")
    print("Matches use shopping frequency, time since last purchase, earlier offer "
          "acceptances, and time as a customer.")
    print("Each candidate's own campaign response is withheld from the comparison. "
          "Time as a customer measures tenure. The file does not track future retention.")
    if incomplete:
        print(f"Set aside {incomplete:,} records with missing matching information.")

    print(f"\nSkip these {example_count} customers this round")
    for accepted, record, features, peers in reversed(ranked[-example_count:]):
        print(f"  Customer {record}: Only {accepted} of {len(peers)} similar "
              "customers accepted the offer.")
        print(f"    This customer: {show_profile(features)}.")
        recency, purchases, offers, _ = features
        reasons = []
        if purchases < typical[1]:
            reasons.append(f"made fewer purchases than the typical historical customer "
                           f"({purchases:g} versus {typical[1]:g})")
        if recency > typical[0]:
            reasons.append(f"went longer since their last purchase "
                           f"({recency:g} versus {typical[0]:g} days)")
        if offers == 0:
            reasons.append("accepted no earlier offers")
        if reasons:
            print("    They " + ". They ".join(reasons) + ".")

    print(f"\nContact these {example_count} customers first")
    for accepted, record, features, peers in ranked[:example_count]:
        print(f"  Customer {record}: {accepted} of {len(peers)} similar "
              "customers accepted the offer.")
        print(f"    This customer: {show_profile(features)}.")
        print("    Three closest historical customers:")
        for neighbor, neighbor_features, response in peers[:3]:
            outcome = "accepted the offer" if response == 1 else "did not accept the offer"
            print(f"      Customer {neighbor} {outcome} — "
                  f"{show_profile(neighbor_features)}.")


if __name__ == "__main__":
    main()
