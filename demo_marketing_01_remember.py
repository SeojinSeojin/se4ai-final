"""Rank contact candidates and describe shopping segments for Sam."""
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
SEGMENTS = {
    "Due for a win-back": "Try one reactivation offer before committing more budget.",
    "Light shoppers": "Try a low-cost offer to encourage another shop.",
    "Store regulars": "Feature in-store offers in the mailer.",
    "Remote regulars": "Feature web ordering and catalog offers.",
    "Mixed-channel regulars": "Offer a promotion they can redeem in-store or online.",
    "Shopping history incomplete": "Check their purchase records before targeting.",
}


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[ceil(len(ordered) * fraction) - 1]


def describe(rows):
    summary = ezr.Tbl([
        ["Purchases", "Recency", "Response", "Wine"],
        *([row[1], row[4], row[2], row[5]] for row in rows),
    ])
    formats = (".1f", ".0f", ".0%", ",.0f")

    def display(column, spec):
        return format(ezr.mid(column), spec) if column.n else "unknown"

    purchases, recency, response, wine = (
        display(column, spec) for column, spec in zip(summary.cols.values(), formats)
    )
    return (
        f"averages of {purchases} purchases, {recency} days since last purchase, "
        f"{response} campaign response, and {wine} in wine spend"
    )


def main():
    source = ezr.Tbl(ezr.csv(str(DATA)))
    index = {column.txt: column.at for column in source.cols.values()}
    records = []
    for row in source.rows:
        web, catalog, store = (row[index[name]] for name in CHANNELS)
        tenure, response, complaint, recency, wine = (
            row[index[name]]
            for name in ("CUSTOMER_DAYS+", "RESPONSE+", "COMPLAIN-", "RECENCY", "MNTWINES")
        )
        purchases = sum((web, catalog, store)) if "?" not in (web, catalog, store) else "?"
        remote = web + catalog if "?" not in (web, catalog) else "?"
        records.append([tenure, purchases, response, complaint, recency, wine, remote, store])

    # Keep only the contact priorities as goals. Retain the other fields for profiles.
    customers = ezr.Tbl([
        ["Tenure+", "Purchases+", "Response+", "Complaints-",
         "Recency", "Wine", "Remote", "Store"],
        *records,
    ])
    eligible = [
        (line, row) for line, row in enumerate(customers.rows, start=2)
        if row[3] == 0 and all(row[column.at] != "?" for column in customers.y)
    ]
    eligible.sort(key=lambda candidate: (ezr.ydist(customers, candidate[1]), candidate[0]))

    print("1. Best customers to contact first")
    print(
        f"{len(eligible):,} of {len(records):,} customers have no recorded complaint "
        "and complete ranking data. The shortlist favors longer tenure, more "
        "purchases, and acceptance of the last campaign, giving each priority "
        "equal weight after scaling."
    )
    print(
        "Purchase totals add web, catalog, and store purchases. "
        "Web visits and deal counts are excluded."
    )
    if eligible:
        print("Use the CSV line number to find each record. Line 1 is the header.")
        print(f"{'CSV line':>8}  {'Customer days':>13}  {'Purchases':>9}  Last campaign")
        for line, row in eligible[:10]:
            tenure, purchases, response = row[:3]
            print(
                f"{line:>8}  {tenure:>13,}  {purchases:>9,}  "
                f"{'Accepted' if response else 'Did not accept'}"
            )

    recencies = [row[4] for row in records if row[4] != "?"]
    volumes = [row[1] for row in records if row[1] != "?"]
    lapsed_at = percentile(recencies, 0.75) if recencies else 0
    regular_at = median(volumes) if volumes else 0
    groups = defaultdict(list)
    for row in records:
        _, purchases, _, _, recency, _, remote, store = row
        if recency == "?" or purchases == "?":
            name = "Shopping history incomplete"
        elif recency >= lapsed_at:
            name = "Due for a win-back"
        elif purchases < regular_at:
            name = "Light shoppers"
        elif store > remote:
            name = "Store regulars"
        elif remote > store:
            name = "Remote regulars"
        else:
            name = "Mixed-channel regulars"
        groups[name].append(row)

    print("\n2. Customer groups and what to do with them")
    print(
        f"Win-back starts at {lapsed_at:g} days since the last purchase, the "
        f"75th percentile. Among the remaining customers, regulars have at least "
        f"{regular_at:g} purchases, the overall median, and are grouped by "
        "whether they buy more in-store or through web and catalog combined."
    )
    for name, action in SEGMENTS.items():
        if rows := groups[name]:
            print(f"- {name} ({len(rows):,}, {len(rows) / len(records):.1%})")
            print(f"  {describe(rows).capitalize()}. {action}")
    print(
        "\nCampaign response describes past behavior. "
        "Use a small test to measure whether outreach increases sales or retention."
    )


if __name__ == "__main__":
    main()
