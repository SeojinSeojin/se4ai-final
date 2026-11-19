"""Summarize customer history and group customers for campaign planning."""

from math import ceil

import ezr


PURCHASE_CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
FEATURES = {
    "RECENCY": "days since last purchase",
    "MNTTOTAL": "total spend",
    "MNTWINES": "wine spend",
}
GOALS = ["CUSTOMER_DAYS+", "Purchases+", "COMPLAIN-"]
CAMPAIGN_IDEAS = {
    ("MNTWINES", "above"): ("High-spending wine shoppers", "Test a wine offer first."),
    ("MNTWINES", "at most"): ("Regular grocery shoppers", "Test a grocery basket offer."),
    ("MNTTOTAL", "at most"): ("Light shoppers", "Try a small mail test before spending on calls."),
}


def marketing_rows():
    source = ezr.csv("data/Marketing_Analytics.csv")
    columns = {name: i for i, name in enumerate(next(source))}
    yield [*FEATURES, *GOALS, "RESPONSE+X", "RecordX"]
    for record, row in enumerate(source, start=1):
        channels = [row[columns[name]] for name in PURCHASE_CHANNELS]
        purchases = "?" if "?" in channels else sum(channels)
        yield [
            *(row[columns[name]] for name in FEATURES),
            row[columns["CUSTOMER_DAYS+"]],
            purchases,
            row[columns["COMPLAIN-"]],
            row[columns["RESPONSE+"]],
            record,
        ]


def segments(node, rules=()):
    if not node.kids:
        yield node, rules
        return
    for child, condition in zip(node.kids, ("at most", "above")):
        yield from segments(child, (*rules, (node.at, condition, node.v)))


def main():
    customers = ezr.Tbl(marketing_rows())
    spend, tenure, purchases, complaint, response, record = (
        customers.names.index(name)
        for name in ("MNTTOTAL", *GOALS, "RESPONSE+X", "RecordX")
    )
    eligible = [
        row for row in customers.rows if all(row[c.at] != "?" for c in customers.y)
    ]
    shortlist = sorted(
        (row for row in eligible if row[complaint] == 0),
        key=lambda row: (ezr.ydist(customers, row), row[response] != 1, row[record]),
    )

    print("Best customers for your contact list")
    print(f"Start with these {min(10, len(shortlist))} customers with no recorded complaints.")
    print("The ranking balances days as a customer and completed purchases, "
          "with past campaign response breaking ties.")
    print("Purchases combine web, catalog and store orders. Record 1 is the first customer after the header.")
    print(f"{'Record':>6}  {'Days as customer':>16}  {'Purchases':>9}  {'Past response':>13}")
    for row in shortlist[:10]:
        replied = {1: "Yes", 0: "No"}.get(row[response], "Unknown")
        print(f"{row[record]:6}  {row[tenure]:16}  {row[purchases]:9}  {replied:>13}")

    print("\nCustomer types for campaign planning")
    print("Past response rates can help decide where to test offers.")
    # Five is an upper bound because each leaf must contain at least a fifth.
    previous_leaf_size = ezr.the.Leaf
    try:
        ezr.the.Leaf = ceil(len(eligible) / 5)
        tree = ezr.tree(customers, eligible)
    finally:
        ezr.the.Leaf = previous_leaf_size

    for number, (group, rules) in enumerate(
        sorted(segments(tree), key=lambda pair: pair[0].mu), start=1
    ):
        profile = ezr.clone(customers, group.rows)
        avg_spend = ezr.mid(profile.cols[spend])
        avg_purchases = ezr.mid(profile.cols[purchases])
        replies = [row[response] for row in group.rows if row[response] != "?"]
        rate = f"{sum(replies) / len(replies):.0%}" if replies else "unknown"
        split = (customers.names[rules[-1][0]], rules[-1][1]) if rules else None
        name, idea = CAMPAIGN_IDEAS.get(split, (f"Customer group {number}", ""))
        print(f"\n{name} ({len(group.rows):,} customers)")
        for at, condition, value in rules:
            if condition == "above" and any(row[at] == "?" for row in group.rows):
                print(f"  {FEATURES[customers.names[at]]} above {value:,} or unknown")
                continue
            print(f"  {FEATURES[customers.names[at]]} {condition} {value:,}")
        print(f"  Average spend {avg_spend:,.0f}, average purchases {avg_purchases:.1f}, "
              f"past campaign response {rate}.")
        if idea:
            print(f"  {idea}")


if __name__ == "__main__":
    main()
