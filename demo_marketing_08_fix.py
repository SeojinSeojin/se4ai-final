"""Find observed comparison customers for two marketing segments."""

from pathlib import Path
from statistics import median

import ezr


PROFILE = {
    "AGE": ("age", "years"),
    "INCOME": ("income", ""),
    "KIDHOME": ("children at home", ""),
    "TEENHOME": ("teens at home", ""),
    "CUSTOMER_DAYS+": ("time as a customer", "days"),
}
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def purchase_counts(customer):
    values = [customer[name] for name in ("NUMDEALSPURCHASES+", *CHANNELS)]
    if "?" in values:
        return None
    deals, *channels = values
    total = sum(channels)
    if 0 <= deals <= total and total > 0:
        return deals, total
    return None


def nearest_pairs(targets, comparators, fields):
    # Passing a separate header lets tenure serve as a matching feature even
    # though it is marked as a goal in the source data.
    header = [field.rstrip("+-") for field in fields]
    table = ezr.Tbl([header, *([c[field] for field in fields]
                              for c in targets + comparators)])
    split = len(targets)
    candidates = list(zip(comparators, table.rows[split:]))
    pairs = []
    for target, profile in zip(targets, table.rows[:split]):
        distance, index = min(
            (ezr.xdist(table, profile, other), index)
            for index, (_, other) in enumerate(candidates)
        )
        pairs.append((distance, target, candidates[index][0]))
    return pairs


def show_profile(left, right, fields):
    descriptions = []
    for field, (label, unit) in fields.items():
        a, b = left[field], right[field]
        a, b = (f"{value:,}" if value != "?" else "unknown" for value in (a, b))
        values = a if a == b and a != "unknown" else f"{a} vs. {b}"
        descriptions.append(f"{label} {values} {unit}".rstrip())
    print("  Profiles (target first) — " + "; ".join(descriptions) + ".")


def report_lapsed(customers):
    print("\n1. Customers who last bought more than 60 days ago")
    lapsed = [c for c in customers if c["RECENCY"] != "?" and c["RECENCY"] > 60]
    targets = [c for c in lapsed if c["RESPONSE+"] == 0]
    responders = [c for c in customers if c["RESPONSE+"] == 1]
    if not targets or not responders:
        print("  No observed pair with a known campaign response.")
        return

    # Compare shopping gaps directly, without using them to select matches.
    responders = [c for c in responders if c["RECENCY"] != "?"]
    if not responders:
        print("  No campaign responders with a known last purchase date.")
        return
    pairs = nearest_pairs(targets, responders, PROFILE)
    _, left, right = min(pairs, key=lambda pair: pair[0])
    delta = median(b["RECENCY"] - a["RECENCY"] for _, a, b in pairs)
    print(f"  Matched {len(pairs):,} lapsed nonresponders against "
          f"{len(responders):,} customers who accepted the latest campaign.")
    print("  Closest pair — the nonresponder last bought "
          f"{left['RECENCY']} days ago. The responder last bought "
          f"{right['RECENCY']} days ago.")
    show_profile(left, right, PROFILE)
    if delta:
        direction = "fewer" if delta < 0 else "more"
        print(f"  Across matches, responders had a median of {abs(delta):g} "
              f"{direction} days since their last purchase.")
    else:
        print("  Across matches, the median difference in days since purchase was zero.")
    accepted = sum(c["RESPONSE+"] == 1 for c in lapsed)
    print(f"  {accepted:,} of {len(targets) + accepted:,} lapsed customers with a "
          "recorded response accepted the latest campaign.")


def report_discounts(customers):
    print("\n2. Customers who buy mostly on discount")
    targets, full_price = [], []
    for customer in customers:
        counts = purchase_counts(customer)
        if counts is None:
            continue
        deals, total = counts
        customer = dict(customer, TotalPurchases=total, DealShare=deals / total)
        if 2 * deals > total:
            targets.append(customer)
        elif 2 * deals < total:
            full_price.append(customer)

    print("  Discount share is deal purchases divided by web, catalog and store "
          "purchases combined. Exactly half and unusable counts are excluded.")
    if not targets or not full_price:
        print("  No observed pair with a majority on each side.")
        return
    fields = dict(PROFILE, TotalPurchases=("total purchases", ""))
    pairs = nearest_pairs(targets, full_price, fields)
    _, left, right = min(pairs, key=lambda pair: pair[0])
    print(f"  Matched {len(pairs):,} mostly-discount shoppers against "
          f"{len(full_price):,} mostly-full-price shoppers.")
    print("  Closest pair — the mostly-discount shopper bought "
          f"{left['NUMDEALSPURCHASES+']} of {left['TotalPurchases']} purchases on deal "
          f"({left['DealShare']:.0%}). The mostly-full-price shopper bought "
          f"{right['NUMDEALSPURCHASES+']} of {right['TotalPurchases']} on deal "
          f"({right['DealShare']:.0%}).")
    show_profile(left, right, fields)
    gap = median(a["DealShare"] - b["DealShare"] for _, a, b in pairs)
    print(f"  Across matches, the median discount-share gap was "
          f"{gap * 100:.1f} percentage points.")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    customers = [{table.names[i]: row[i] for i in table.cols} for row in table.rows]
    print("Each shopper is paired with their closest observed comparison shopper. "
          "The same shopper can serve as a match more than once.")
    print("Matching gives equal weight to age, income, children and teens at home, "
          "and time as a customer after putting them on the same scale. "
          "The discount comparison also matches on total purchases.")
    report_lapsed(customers)
    report_discounts(customers)
    print("\nThese comparisons describe past behavior. They do not tell us "
          "whether a mailer or phone call would change it.")


if __name__ == "__main__":
    main()
