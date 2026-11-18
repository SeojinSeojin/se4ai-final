"""Explain a sample contact shortlist using historical customer records."""

from pathlib import Path
from random import Random
from statistics import mean

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
PROFILE = {
    "RECENCY": "days since last purchase",
    "MNTTOTAL": "total recorded spend",
    "MNTWINES": "recorded wine spend",
    "NUMWEBPURCHASES+": "online purchases",
    "NUMCATALOGPURCHASES+": "catalog purchases",
    "NUMSTOREPURCHASES+": "store purchases",
}
PURCHASE_COLUMNS = (
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
)
NEIGHBORS = 25
SHORTLIST_FRACTION = 0.10


def purchases(row, columns):
    counts = [row[columns[name]] for name in PURCHASE_COLUMNS]
    return sum(counts) if "?" not in counts else None


def explain_examples(neighbors, columns, response):
    for record_id, row, _ in neighbors[:5]:
        result = "responded" if row[response] == 1 else "did not respond"
        habits = ", ".join(
            f"{value} {label}" for label, value in zip(PROFILE.values(), row_profile(row, columns))
        )
        print(f"    Record {record_id} {result} | {habits}")


def row_profile(row, columns):
    return [row[columns[name]] for name in PROFILE]


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    columns = {name: index for index, name in enumerate(header)}
    response = columns["RESPONSE+"]
    tenure = columns["CUSTOMER_DAYS+"]
    # Record numbers count data rows starting at 1. The file has no customer ID.
    unique_records = {}
    for record_id, row in enumerate(source, start=1):
        unique_records.setdefault(tuple(row), record_id)
    records = [(record_id, row) for row, record_id in unique_records.items()]
    Random(42).shuffle(records)
    split = len(records) * 4 // 5
    history = [
        (record_id, row, row_profile(row, columns))
        for record_id, row in records[:split]
        if row[response] in (0, 1) and purchases(row, columns) is not None
        and row[tenure] != "?"
    ]
    candidates = records[split:]
    # Give ezr the selected inputs without goal suffixes, since here we
    # compare customers on these already-observed shopping habits.
    profile_names = [name.rstrip("+-") for name in PROFILE]
    table = ezr.Tbl([profile_names] + [profile for _, _, profile in history])
    purchase_scale = ezr.adds(purchases(row, columns) for _, row, _ in history)
    tenure_scale = ezr.adds(row[tenure] for _, row, _ in history)
    baseline = mean(row[response] for _, row, _ in history)
    ranked = []
    for record_id, row in candidates:
        profile = row_profile(row, columns)
        nearest = sorted(
            history,
            key=lambda peer: (ezr.xdist(table, profile, peer[2]), peer[0]),
        )[:NEIGHBORS]
        replies = sum(peer[response] for _, peer, _ in nearest)
        purchase_average = mean(purchases(peer, columns) for _, peer, _ in nearest)
        tenure_average = mean(peer[tenure] for _, peer, _ in nearest)
        score = (0.6 * replies / len(nearest)
                 + 0.25 * ezr.norm(purchase_scale, purchase_average)
                 + 0.15 * ezr.norm(tenure_scale, tenure_average))
        ranked.append((score, record_id, profile, nearest, replies,
                       purchase_average, tenure_average))
    ranked.sort(key=lambda example: (-example[0], example[1]))
    budget = max(1, int(len(ranked) * SHORTLIST_FRACTION))

    print("Mail and phone shortlist for Sam")
    print(f"With a sample budget of {budget} contacts for {len(ranked)} customers, "
          "start at the top of the ranking.")
    print(f"Across {len(history)} historical customers, {baseline:.0%} responded.")
    print("The ranking gives most weight to past campaign response among similar "
          "customers, then to purchase activity and time as a customer.")
    print("Time as a customer is the only staying-power measure used here. "
          "The file does not track who stayed after the campaign.")
    print("Record numbers count data rows, starting at 1 after the header. "
          "Identical records are counted once.")

    _, record_id, profile, peers, replies, buying, days = ranked[0]
    print(f"\nContact record {record_id}, ranked first.")
    print(f"  {replies} of its {len(peers)} closest historical customers responded. "
          f"They averaged {buying:.1f} purchases and {days:,.0f} days as customers.")
    print("  This customer's shopping history | " + ", ".join(
        f"{value} {label}" for label, value in zip(PROFILE.values(), profile)
    ))
    print("  Five closest historical customers and what they did")
    explain_examples(peers, columns, response)

    _, record_id, _, peers, replies, buying, days = ranked[-1]
    print(f"\nSkip record {record_id} on this budget. It ranked {len(ranked)} of {len(ranked)}.")
    print(f"  Only {replies} of its {len(peers)} closest historical customers responded "
          f"({replies / len(peers):.0%} versus {baseline:.0%} across the file's historical sample).")
    print(f"  Those customers averaged {buying:.1f} purchases versus "
          f"{purchase_scale.mu:.1f} across the historical sample, and "
          f"{days:,.0f} days as customers versus {tenure_scale.mu:,.0f}.")
    print("  Put the limited budget toward customers with stronger evidence of response "
          "and buying activity.")


if __name__ == "__main__":
    main()
