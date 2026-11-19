"""Compare each customer with their nearest observed counterpart."""

from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PROFILE = {
    "AGE": "age (years)",
    "INCOME": "recorded income",
    "KIDHOME": "children at home",
    "TEENHOME": "teens at home",
    "CUSTOMER_DAYS": "time as a customer (days)",
}


def discount_share(row, deal_column, purchase_columns):
    counts = [row[column] for column in (deal_column, *purchase_columns)]
    if any(value == "?" or value < 0 for value in counts):
        return None
    deals, *channels = counts
    total = sum(channels)
    # Deal purchases are treated as a subset of purchases across the channels.
    if total == 0 or deals > total:
        return None
    return deals / total


def report(title, target, comparison, matching, profile_labels, measure, unit, change_unit):
    print(f"\n{title}")
    print(f"Matched {len(target):,} customers against {len(comparison):,} "
          "eligible counterparts. A counterpart can be used more than once.")
    if not target or not comparison:
        print("There are too few eligible customers to make this comparison.")
        return

    pairs = []
    for row in target:
        distance, counterpart = min(
            ((ezr.xdist(matching, row, candidate), candidate)
             for candidate in comparison),
            key=lambda match: match[0],
        )
        pairs.append((distance, row, counterpart))

    _, row, counterpart = min(pairs, key=lambda pair: pair[0])
    differences = [
        f"{label} {row[col.at]:,} → {counterpart[col.at]:,}"
        if "?" not in (row[col.at], counterpart[col.at])
        else f"{label} unavailable for one or both customers"
        for col, label in profile_labels
        if row[col.at] != counterpart[col.at] or row[col.at] == "?"
    ]
    print("Closest pair, from target customer to counterpart.")
    print("  Profile differences: " + (", ".join(differences) if differences else
                                          "none across the matching fields") + ".")
    first, second = measure(row), measure(counterpart)
    change = median(measure(other) - measure(original)
                    for _, original, other in pairs)
    print(f"  {unit.capitalize()}: {first:.1f} → {second:.1f}.")
    print(f"  Median change across matched pairs: {change:+.1f} "
          f"{change_unit}.")


def main():
    data = ezr.Tbl(ezr.csv(str(DATA)))
    index = {name.rstrip("+-"): at for at, name in enumerate(data.names)
             if not name.endswith("X")}
    profile_labels = [(data.cols[index[name]], label)
                      for name, label in PROFILE.items()]
    # Use these fields only, including tenure even though it is marked '+'.
    matching = ezr.o(x=[col for col, _ in profile_labels])
    print("Closest customers are matched on age, income, children and teens "
          "at home, and time as a customer.")

    recency, response = index["RECENCY"], index["RESPONSE"]
    inactive = [row for row in data.rows
                if row[recency] != "?" and row[recency] > 60]
    report(
        "1. Who still responds after more than 60 days without buying?",
        [row for row in inactive if row[response] == 0],
        [row for row in inactive if row[response] == 1],
        matching, profile_labels, lambda row: row[recency],
        "days since last purchase", "days",
    )
    print("  In each pair, the first customer did not respond to the last "
          "campaign and the second customer did.")

    deal_column = index["NUMDEALSPURCHASES"]
    purchase_columns = [index[name] for name in (
        "NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES")]
    shares = {id(row): discount_share(row, deal_column, purchase_columns)
              for row in data.rows}
    valid = [row for row in data.rows if shares[id(row)] is not None]
    report(
        "2. How do mostly-on-deal buyers compare with mostly-full-price buyers?",
        [row for row in valid if shares[id(row)] > 0.5],
        [row for row in valid if shares[id(row)] < 0.5],
        matching, profile_labels, lambda row: 100 * shares[id(row)],
        "purchases on deal (%)", "percentage points",
    )
    excluded = len(data.rows) - len(valid)
    ties = sum(shares[id(row)] == 0.5 for row in valid)
    print(f"  Deal share uses web, catalog, and store purchases. "
          f"Excluded {ties} customers with a 50/50 split and "
          f"{excluded} with unusable purchase counts.")


if __name__ == "__main__":
    main()
