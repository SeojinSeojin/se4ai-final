"""Describe campaign nonresponders and frequent browsers who buy little."""

from statistics import quantiles

from demo_marketing_01_remember import CHANNELS, purchase_count, read_customers
from demo_marketing_02_guess import RESPONSE
from demo_marketing_03_certify import compare, show


VISITS = "NUMWEBVISITSMONTH+"


def child_at_home(row):
    count = row["KIDHOME"]
    return None if count is None else count > 0


def profile(rows, segment, measures):
    for label, metric, fmt in measures:
        show(label, compare(rows, segment, metric), fmt, 0.05 / len(measures))


def main():
    rows = [row for _, row in read_customers()]
    print("1. What do customers who ignored the last campaign have in common?")
    campaign = [row for row in rows if row[RESPONSE] in (0, 1)]
    if campaign:
        ignored = sum(row[RESPONSE] == 0 for row in campaign)
        print(f"  {ignored:,} of {len(campaign):,} customers with a recorded outcome "
              "did not respond. Figures below compare nonresponders with responders.")
        profile(campaign, lambda row: row[RESPONSE] == 0, (
            ("Average days since last purchase", lambda row: row["RECENCY"], ".0f"),
            ("Average total spending", lambda row: row["MNTTOTAL"], ",.0f"),
            ("Households with a child at home", child_at_home, ".0%"),
            ("Average income", lambda row: row["INCOME"], ",.0f"),
            ("Average number of earlier campaigns accepted",
             lambda row: row["ACCEPTEDCMPOVERALL"], ".2f"),
        ))
    else:
        print("  There are no recorded campaign outcomes to compare.")

    print("\n2. Why do some customers visit the website often but buy little?")
    complete = [row for row in rows
                if all(row[name] is not None for name in (VISITS, *CHANNELS))]
    if len(complete) < 2:
        print("  There are too few complete visit and purchase records to compare.")
        return

    visit_cutoff = quantiles([row[VISITS] for row in complete], method="inclusive")[2]
    purchase_cutoff = quantiles([purchase_count(row) for row in complete], method="inclusive")[0]
    frequent = [row for row in complete if row[VISITS] >= visit_cutoff]

    def buys_little(row):
        return purchase_count(row) <= purchase_cutoff

    light = sum(map(buys_little, frequent))
    print(f"  {light:,} of {len(frequent):,} frequent visitors recorded "
          f"{purchase_cutoff:g} or fewer purchases across all channels.")
    print(f"  Frequent means {visit_cutoff:g} or more web visits in a month. "
          "Both cutoffs come from the full records with visit and purchase counts "
          "(top quarter for visits and bottom quarter for purchases, including ties).")
    print("  Figures compare frequent visitors who buy little with other frequent visitors.")
    profile(frequent, buys_little, (
        ("Average income", lambda row: row["INCOME"], ",.0f"),
        ("Households with a child at home", child_at_home, ".0%"),
        ("Average online purchases", lambda row: row[CHANNELS[0]], ".1f"),
        ("Average catalog purchases", lambda row: row[CHANNELS[1]], ".1f"),
        ("Average in-store purchases", lambda row: row[CHANNELS[2]], ".1f"),
    ))
    print("  The records show shopping habits. Finding out why people browse without "
          "buying would require data on what happens during their visits.")


if __name__ == "__main__":
    main()
