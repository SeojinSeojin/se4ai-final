"""Find the closest observed customer comparisons for two marketing segments."""

from pathlib import Path
from statistics import median

import ezr


PROFILE = (
    "AGE", "INCOME", "KIDHOME", "TEENHOME", "CUSTOMER_DAYS+",
    "marital_status", "education",
)
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def add_profile_categories(table):
    """Count marital status and education as one matching factor each."""
    categories = [
        [i for i, name in enumerate(table.names)
         if name.startswith(prefix) and not name.endswith("X")]
        for prefix in ("MARITAL_", "EDUCATION_")
    ]
    for row in table.rows:
        for indices in categories:
            values = [row[i] for i in indices]
            active = [i for i in indices if row[i] == 1]
            row.append(table.names[active[0]]
                       if values.count("?") == 0 and len(active) == 1 else "?")
    table.names.extend(("marital_status", "education"))


def closest_pairs(table, features, targets, comparisons):
    # These selected columns serve as matching inputs even when the source
    # marks a column, such as customer tenure, as a goal.
    matching = ezr.o(x=[])
    for name in features:
        position = table.names.index(name)
        column = ezr.Col(name, position)
        for row in table.rows:
            ezr.add(column, row[position])
        matching.x.append(column)

    pairs = []
    for target in targets:
        distance, _, peer = min(
            (ezr.xdist(matching, target, peer), index, peer)
            for index, peer in enumerate(comparisons)
        )
        pairs.append((distance, target, peer))
    return pairs


def profile_example(target, peer, at):
    def show(row):
        age, income, tenure = (row[at[name]] for name in
                               ("AGE", "INCOME", "CUSTOMER_DAYS+"))
        income = "unknown" if income == "?" else f"{income:,}"
        return f"age {age}, income {income}, customer for {tenure} days"

    return f"({show(target)}) vs. ({show(peer)})"


def report_response(table, at):
    recency, response = at["RECENCY"], at["RESPONSE+"]
    inactive = [row for row in table.rows
                if row[recency] != "?" and row[recency] > 60]
    targets = [row for row in inactive if row[response] == 0]
    responders = [row for row in table.rows
                  if row[response] == 1 and row[recency] != "?"]

    print("1. Customers who last bought more than 60 days ago")
    already_responded = sum(row[response] == 1 for row in inactive)
    print(f"   {already_responded} of {len(inactive)} customers in this group "
          "responded to the recorded campaign.")
    if not targets or not responders:
        print("   There are too few eligible records for a matched comparison.")
        return

    pairs = closest_pairs(table, PROFILE, targets, responders)
    distance, target, peer = min(pairs, key=lambda pair: pair[0])
    within_60 = sum(peer[recency] <= 60 for _, _, peer in pairs)
    print(f"   Of {len(pairs)} nonresponders, {within_60} had a closest responder "
          "who bought within 60 days.")
    print(f"   Median time since purchase was "
          f"{median(target[recency] for _, target, _ in pairs):g} days for these "
          f"nonresponders and {median(peer[recency] for _, _, peer in pairs):g} "
          "days for their matched responders.")
    print(f"   Closest pair: {target[recency]} days since purchase and no response "
          f"vs. {peer[recency]} days and a response.")
    if distance == 0:
        print("   They match on every profile field used here. The records show "
              "a difference in response even with the same time since purchase.")
    print(f"   Their profiles: {profile_example(target, peer, at)}.")


def report_discounts(table, at):
    deals = at["NUMDEALSPURCHASES+"]
    channels = [at[name] for name in CHANNELS]
    shares = {}
    discount, full_price = [], []
    for row in table.rows:
        counts = [row[i] for i in channels]
        if row[deals] == "?" or "?" in counts:
            continue
        total = sum(counts)
        if total <= 0 or not 0 <= row[deals] <= total:
            continue
        shares[id(row)] = row[deals], total
        if 2 * row[deals] > total:
            discount.append(row)
        elif 2 * row[deals] < total:
            full_price.append(row)

    print("\n2. Customers who mostly buy on discount")
    print("   Discount share is deal purchases divided by all web, catalog, "
          "and store purchases. The remaining purchases count as full price.")
    if not discount or not full_price:
        print("   There are too few eligible records for a matched comparison.")
        return

    pairs = closest_pairs(table, PROFILE + ("RECENCY",), discount, full_price)
    _, target, peer = min(pairs, key=lambda pair: pair[0])
    differences = []
    for _, buyer, comparison in pairs:
        buyer_deals, buyer_total = shares[id(buyer)]
        peer_deals, peer_total = shares[id(comparison)]
        differences.append(buyer_deals / buyer_total - peer_deals / peer_total)

    target_deals, target_total = shares[id(target)]
    peer_deals, peer_total = shares[id(peer)]
    print(f"   Across {len(pairs)} matched discount buyers, the median gap was "
          f"{100 * median(differences):.0f} percentage points.")
    print(f"   Closest pair: {target_deals} of {target_total} purchases on deal "
          f"({target_deals / target_total:.0%}) vs. {peer_deals} of {peer_total} "
          f"({peer_deals / peer_total:.0%}).")
    print(f"   Their profiles: {profile_example(target, peer, at)}. "
          f"Their last purchases were {target[at['RECENCY']]} and "
          f"{peer[at['RECENCY']]} days ago, respectively.")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    add_profile_categories(table)
    at = {name: i for i, name in enumerate(table.names)}
    print("Closest customer matches by age, income, household, education, "
          "and customer tenure. The discount comparison also uses time since "
          "last purchase. A customer can serve as a match more than once.\n")
    report_response(table, at)
    report_discounts(table, at)


if __name__ == "__main__":
    main()
