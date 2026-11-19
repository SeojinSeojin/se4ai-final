"""Compare each target customer with their closest eligible peer."""
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
LAPSED_DAYS = 60
PROFILE = ("AGE", "INCOME", "KIDHOME", "TEENHOME", "CUSTOMER_DAYS+")
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def closest_pairs(table, targets, peers):
    """Match on the profile alone, with replacement and ties in file order."""
    # Precompute ezr's normalized values once instead of scaling at every match.
    def profile(row):
        return tuple(
            ezr.norm(col, row[col.at]) if row[col.at] != "?" else None
            for col in table.x
        )

    candidates = [(row, profile(row)) for row in peers]
    for target in targets:
        values = profile(target)

        def distance(candidate):
            return ezr.dist(
                (1 if a is None or b is None else abs(a - b)
                 for a, b in zip(values, candidate[1])),
                len(values),
            )

        peer, _ = min(candidates, key=distance)
        yield target, peer


def report(title, table, targets, peers, measure, description, unit):
    print(f"\n{title}")
    if not targets or not peers:
        print("There are too few eligible customers to make this comparison.")
        return

    pairs = list(closest_pairs(table, targets, peers))
    target_values = [measure(target) for target, _ in pairs]
    peer_values = [measure(peer) for _, peer in pairs]
    gaps = [abs(a - b) for a, b in zip(target_values, peer_values)]
    closest = min(range(len(pairs)), key=gaps.__getitem__)

    print(f"Matched {len(pairs):,} customers to their nearest peers "
          f"from a pool of {len(peers):,}.")
    print(f"The smallest {description} gap among those matches was "
          f"{gaps[closest]:.2f} {unit} "
          f"({target_values[closest]:.2f} vs. {peer_values[closest]:.2f}).")
    print(f"The median gap was {median(gaps):.2f} {unit}. "
          f"The group medians were {median(target_values):.2f} "
          f"and {median(peer_values):.2f}, respectively.")
    return pairs


def report_shopping(pairs, channels):
    if pairs:
        print("Median differences in recorded purchases per customer "
              "(target customer minus matched peer):")
        for label, at in channels:
            shifts = [target[at] - peer[at] for target, peer in pairs
                      if target[at] != "?" and peer[at] != "?"]
            if shifts:
                print(f"  {label} {median(shifts):+g}")


def main():
    rows = ezr.csv(str(DATA))
    names = next(rows)
    index = {name: at for at, name in enumerate(names)}
    # The tenure column is a goal in the source. Use it as a profile input here.
    profile_header = [
        name.rstrip("+-") if name in PROFILE else f"{name}X" for name in names
    ]
    table = ezr.Tbl([profile_header, *rows])
    recency = index["RECENCY"]
    response = index["RESPONSE+"]
    deals = index["NUMDEALSPURCHASES+"]
    channels = [(label, index[name])
                for label, name in zip(("Online", "Catalog", "In store"), CHANNELS)]

    print("Customer comparisons for Sam")
    print("Peers are matched by age, income, children and teens at home, "
          "and time as a customer. A peer can match more than one customer.")

    lapsed = [row for row in table.rows
              if row[recency] != "?" and row[recency] > LAPSED_DAYS]
    active_responders = [row for row in table.rows
                         if row[recency] != "?" and row[recency] <= LAPSED_DAYS
                         and row[response] == 1]
    pairs = report(
        "Customers who last bought over 60 days ago vs. recent buyers who responded",
        table, lapsed, active_responders, lambda row: row[recency],
        "time-since-last-purchase", "days",
    )
    if pairs:
        known = [row for row, _ in pairs if row[response] != "?"]
        if known:
            responded = sum(row[response] == 1 for row in known)
            print(f"{responded:,} of {len(known):,} lapsed customers "
                  f"with a recorded response also responded ({responded / len(known):.1%}).")

    report_shopping(pairs, channels)

    shares = {}
    discount_buyers, full_price_buyers = [], []
    for row in table.rows:
        counts = [row[at] for _, at in channels]
        if row[deals] == "?" or "?" in counts:
            continue
        total = sum(counts)
        if total <= 0 or not 0 <= row[deals] <= total:
            continue
        shares[id(row)] = 100 * row[deals] / total
        if 2 * row[deals] > total:
            discount_buyers.append(row)
        elif 2 * row[deals] < total:
            full_price_buyers.append(row)

    print("\nDiscount share uses deal purchases divided by web, catalog, and store "
          "purchases combined. The comparison uses strict majorities on each side.")
    pairs = report(
        "Mostly discount buyers vs. mostly full-price buyers",
        table, discount_buyers, full_price_buyers,
        lambda row: shares[id(row)], "discount-share", "percentage points",
    )
    report_shopping(pairs, channels)
    print("\nThese comparisons describe past behavior. "
          "They do not measure whether a mailing or phone call would change it.")


if __name__ == "__main__":
    main()
