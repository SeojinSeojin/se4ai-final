"""Compare each customer with the closest peer who had a different outcome."""

from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import CHANNELS, PROFILE, fit


def deal_share(row):
    deals = row["NUMDEALSPURCHASES+"]
    counts = [row[name] for name in CHANNELS.values()]
    if "?" in counts or deals == "?":
        return None
    total = sum(counts)
    if total > 0 and 0 <= deals <= total:
        return 100 * deals / total
    return None


def compare(title, description, table, group, peers, measures):
    print(f"\n{title}")
    print(description)
    if not group or not peers:
        print("There are too few complete records to make this comparison.")
        return

    pairs = []
    for number in group:
        profile = table.rows[number - 1]
        distance, peer = min(
            (ezr.xdist(table, profile, table.rows[peer - 1]), peer)
            for peer in peers
        )
        pairs.append((distance, number, peer))

    print(f"Matched {len(pairs):,} customers to their closest peers from "
          f"{len(peers):,} eligible records.")
    print("Typical difference below means the median change from customer to matched peer.")
    _, number, peer = min(pairs)
    print(f"The closest pair is customer row {number:,} and peer row {peer:,}.")
    if table.rows[number - 1] == table.rows[peer - 1]:
        print("They match exactly on age, income, children and teens at home.")
    for label, values, unit in measures:
        changes = [values[right] - values[left] for _, left, right in pairs
                   if values[left] != "?" and values[right] != "?"]
        if changes:
            result = f"  {label} — {median(changes):+.1f}{unit} typically."
            if values[number] != "?" and values[peer] != "?":
                result += f" Closest pair {values[number]:.1f} → {values[peer]:.1f}."
            print(result)


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    names = next(source)
    rows = list(source)
    table = fit(names, rows, PROFILE, ())
    customers = {number: dict(zip(names, row))
                 for number, row in enumerate(rows, start=1)
                 if "?" not in table.rows[number - 1]}

    print("Closest peers are matched on age, income, and counts of children and teens "
          "at home. A peer can match more than one customer. Row numbers start at 1 "
          "after the header.")
    print("These comparisons describe past behavior and can inform an outreach test.")

    lapsed = {number: row for number, row in customers.items()
              if row["RECENCY"] != "?" and row["RECENCY"] > 60}
    compare(
        "What differs between lapsed customers and similar customers who still respond?",
        "Both groups last bought more than 60 days ago. The customers did not respond "
        "to the last campaign. Their peers did.",
        table,
        [number for number, row in lapsed.items() if row["RESPONSE+"] == 0],
        [number for number, row in lapsed.items() if row["RESPONSE+"] == 1],
        [(label, {number: row[column] for number, row in lapsed.items()}, unit)
         for label, column, unit in (
             ("Days since last purchase", "RECENCY", " days"),
             ("Earlier campaigns accepted", "ACCEPTEDCMPOVERALL", ""),
             ("Total recorded spending", "MNTTOTAL", ""),
         )],
    )

    shares = {number: share for number, row in customers.items()
              if (share := deal_share(row)) is not None}
    compare(
        "What differs between discount shoppers and similar full-price shoppers?",
        "We estimate the discount share by dividing deal purchases by all store, web "
        "and catalog purchases. Above 50% counts as mostly discount. Below 50% counts "
        "as mostly full price.",
        table,
        [number for number, share in shares.items() if share > 50],
        [number for number, share in shares.items() if share < 50],
        [
            ("Share bought on a deal (%)", shares, " percentage points"),
            ("Total recorded spending", {number: row["MNTTOTAL"]
                                         for number, row in customers.items()}, ""),
        ],
    )


if __name__ == "__main__":
    main()
