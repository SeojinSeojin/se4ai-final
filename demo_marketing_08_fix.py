"""Find the closest observed comparisons for lapsed and discount shoppers."""

from statistics import mean

import ezr
from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import RESPONSE, SIGNUP


def compare(title, names, groups, measures):
    """Match each customer to the closest record in the comparison group."""
    print(f"\n{title}")
    targets = [row for row in groups if row[-1] == 0]
    peers = [row for row in groups if row[-1] == 1]
    print(f"  {len(targets):,} customers to compare and {len(peers):,} possible matches.")
    if not targets or not peers:
        print("  There are too few usable records to make this comparison.")
        return

    table = ezr.Tbl([names, *groups])

    def match(row):
        return min((ezr.xdist(table, row, peer), peer[0], peer) for peer in peers)

    pairs = [(match(row), row) for row in targets]
    (_, _, peer), row = min(pairs)
    print(f"  Closest pair in the file (CSV lines {row[0]:,} and {peer[0]:,}).")
    for col in table.x:
        a, b = row[col.at], peer[col.at]
        label = {
            "INCOME": "Income", "AGE": "Age", "KIDHOME": "Children at home",
            "TEENHOME": "Teens at home", "RECENCY": "Days since last purchase",
        }[col.txt]
        print(f"    {label}: {a:,g} vs {b:,g}.")
    print("  The first value is for the customer group in the question.")
    for name, label, spec in measures:
        at = names.index(name)
        if name == "Response+":
            print("  The first customer passed on the last campaign. The second responded.")
            continue
        print(f"  {label} in this pair: {row[at]:{spec}} vs {peer[at]:{spec}}.")
        values = [(a[at], b[at]) for (_, _, b), a in pairs
                  if a[at] != "?" and b[at] != "?"]
        if values:
            left, right = zip(*values)
            print(f"  {label} across {len(values):,} matched pairs (averages): "
                  f"{mean(left):{spec}} vs {mean(right):{spec}}.")


def main():
    source = ezr.csv(str(DATA))
    column = next(source).index
    features = (*SIGNUP, "RECENCY")
    feature_at = [column(name) for name in features]
    channels = [column(name) for name in CHANNELS]
    response, earlier, deals = map(column, (RESPONSE, "ACCEPTEDCMPOVERALL",
                                            "NUMDEALSPURCHASES+"))
    lapsed, discount = [], []
    for line, row in enumerate(source, start=2):
        profile = [row[at] for at in feature_at]
        if "?" in profile:
            continue
        if profile[-1] > 60 and row[response] in (0, 1):
            lapsed.append([line, *profile, row[earlier], row[response]])
        counts = [row[at] for at in (*channels, deals)]
        if "?" in counts:
            continue
        total, discounted = sum(counts[:-1]), counts[-1]
        if total > 0 and 0 <= discounted <= total and 2 * discounted != total:
            discount.append([line, *profile, discounted / total, total,
                             int(2 * discounted < total)])

    names = ["CsvLineX", *features]
    print("Each customer is matched to the closest available comparison using income, age, "
          "children and teens at home, and days since last purchase. A match can be reused.")
    print("Matching uses complete records for those five details.")
    print("\nBoth groups below last bought more than 60 days ago.")
    compare("Lapsed shoppers who skipped the last campaign vs those who responded",
            [*names, "EarlierOffersX", "Response+"], lapsed,
            (("EarlierOffersX", "Earlier offers accepted", ".2f"),
             ("Response+", "Last campaign response", ".0%")))

    print("\nDiscount share is deal purchases divided by purchases across web, catalog and "
          "stores. We compare shares above and below half, leaving out ties and "
          "records without usable counts.")
    compare("Mostly discount shoppers vs mostly full-price shoppers",
            [*names, "DealShareX", "PurchasesX", "MostlyFullPrice+"], discount,
            (("DealShareX", "Purchases on discount", ".1%"),
             ("PurchasesX", "Total purchases", ".1f")))
    print("\nThese comparisons describe past shopping and campaign behavior.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
