"""Find the closest observed customer pairs on opposite sides of each question."""

from itertools import chain, product

import ezr
from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import SIGNUP


COLUMNS = (*SIGNUP, "RECENCY", "CUSTOMER_DAYS+", "Purchases")
LABELS = ("Age", "Income", "Young children at home", "Teens at home",
          "Days since last purchase", "Days as a customer", "Total purchases")


def closest_pair(table, left, right, left_label, right_label):
    if not left or not right:
        print("  There are no records to compare in one or both groups.")
        return None

    a, b = min(product(left, right), key=lambda pair: ezr.xdist(table, *pair))
    print(f"  Closest pair across {len(left):,} {left_label} and "
          f"{len(right):,} {right_label} (CSV lines {a[-1]} and {b[-1]}).")
    changes = [f"{label.lower()} {x:,} vs. {y:,}"
               for label, x, y in zip(LABELS, a, b) if x != y]
    if changes:
        print(f"  The first and second customers differ on {', '.join(changes)}.")
    else:
        print("  The two customers have the same values on all matching measures.")
    return a, b


def main():
    source = ezr.csv(str(DATA))
    columns = {name: at for at, name in enumerate(next(source))}
    inputs = [columns[name] for name in COLUMNS[:-1]]
    channels = [columns[name] for name in CHANNELS]
    response, deals = (columns[name] for name in ("RESPONSE+", "NUMDEALSPURCHASES+"))
    records = {}
    responses = {}
    seen = set()
    for line, row in enumerate(source, start=2):
        original = tuple(row)
        if original in seen:
            continue
        seen.add(original)
        profile = original[:response] + original[response + 1:]
        responses.setdefault(profile, set()).add(row[response])
        counts = [row[at] for at in channels]
        total = "?" if "?" in counts else sum(counts)
        record = (*[row[at] for at in inputs], total, row[response], row[deals])
        if "?" not in record[:len(COLUMNS)]:
            records[line] = (record, profile)

    header = [name.rstrip("+-") for name in COLUMNS] + ["ResponseX", "DealsX", "LineX"]
    table = ezr.Tbl(chain([header], ([*row, line] for line, (row, _) in records.items())))
    print("I looked for the closest observed pair in each comparison, matching on age,")
    print("income, household, days since last purchase, customer tenure and total purchases.")
    print("Each pair is an example from the records. It shows what can differ between")
    print("otherwise similar customers, without establishing what drives their choices.")

    print("\nAfter more than 60 days without a purchase, how similar are customers who still respond?")
    lapsed = [row for row in table.rows if row[4] > 60]
    comparable = [row for row in lapsed if len(responses[records[row[-1]][1]] - {"?"}) <= 1]
    excluded = len(lapsed) - len(comparable)
    if excluded:
        print(f"  I set aside {excluded} records with identical details but conflicting replies.")
    ignored = [row for row in comparable if row[-3] == 0]
    replied = [row for row in comparable if row[-3] == 1]
    pair = closest_pair(table, ignored, replied, "nonresponders", "responders")
    if pair:
        a, b = pair
        print(f"  The first went {a[4]} days without buying and ignored the recorded campaign.")
        print(f"  The second went {b[4]} days without buying and responded.")

    print("\nHow similar are customers who mostly buy on discount and those who mostly pay full price?")
    print("  I estimate the discount share by dividing discount purchases by total web,")
    print("  catalog and store purchases. Shares above and below half define the groups.")
    eligible = [row for row in table.rows if row[-2] != "?" and 0 <= row[-2] <= row[6]
                and row[6] > 0]
    discount = [row for row in eligible if 2 * row[-2] > row[6]]
    full_price = [row for row in eligible if 2 * row[-2] < row[6]]
    pair = closest_pair(table, discount, full_price, "mostly-discount shoppers",
                        "mostly-full-price shoppers")
    if pair:
        for label, row in zip(("First", "Second"), pair):
            print(f"  {label} customer bought on discount {row[-2]} of {row[6]} times "
                  f"({row[-2] / row[6]:.0%}).")


if __name__ == "__main__":
    main()
