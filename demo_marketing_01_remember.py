"""Rank customers and describe outreach segments using their purchase history."""

from pathlib import Path

import ezr


FEATURES = {
    "MNTWINES": "Wine spend",
    "MNTTOTAL": "Total spend",
    "NUMDEALSPURCHASES+": "Deal purchases",
    "NUMWEBPURCHASES+": "Online purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "Store purchases",
}
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
GOALS = ("CUSTOMER_DAYS+", "RECENCY", "COMPLAIN-")
NAMES = [*FEATURES.values(), "Purchases+", "Customer days+", "Days since last purchase-",
         "Complaint-", "Last campaign response", "CSV lineX"]
PURCHASES, TENURE, RECENCY, COMPLAINT, RESPONSE, LINE = range(len(FEATURES), len(NAMES))

PLANS = {
    ("total spend ≤ 126",): (
        "Light shoppers", "Save paid outreach for a small win-back offer test."
    ),
    ("total spend > 126", "online purchases ≤ 4"): (
        "Higher spenders who buy less online",
        "Test a mailed store or catalog offer and track redemptions."
    ),
    ("total spend > 126", "online purchases > 4"): (
        "Frequent shoppers who buy online",
        "Test a phone call for a wine offer with past campaign responders and compare with mail."
    ),
}


def load_customers():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    columns = {name: index for index, name in enumerate(next(source))}
    yield NAMES
    for line, row in enumerate(source, start=2):
        values = {name: row[columns[name]] for name in (*FEATURES, *GOALS, "RESPONSE+")}
        counts = [values[name] for name in CHANNELS]
        purchases = "?" if "?" in counts else sum(counts)
        yield [*(values[name] for name in FEATURES), purchases,
               *(values[name] for name in GOALS), values["RESPONSE+"], line]


def profile(rows):
    def average(at, fmt):
        col = ezr.adds(row[at] for row in rows)
        return format(ezr.mid(col), fmt) if col.n else "unknown"

    return (f"{average(PURCHASES, '.1f')} purchases, "
            f"{average(TENURE, '.0f')} days as a customer, "
            f"{average(RECENCY, '.0f')} days since last purchase, "
            f"{average(RESPONSE, '.0%')} accepted the last campaign, "
            f"{average(COMPLAINT, '.1%')} had a recorded complaint")


def segments(table, node, rules=()):
    if not node.kids:
        yield node.rows, rules
        return
    name = table.names[node.at].lower()
    yield from segments(table, node.kids[0], (*rules, f"{name} ≤ {node.v:g}"))
    yield from segments(table, node.kids[1], (*rules, f"{name} > {node.v:g}"))


def main():
    customers = ezr.Tbl(load_customers())
    complete = [row for row in customers.rows if all(row[col.at] != "?" for col in customers.y)]
    ranked = sorted((row for row in complete if row[COMPLAINT] == 0),
                    key=lambda row: (ezr.ydist(customers, row), row[RESPONSE] != 1))

    print("Who are our best customers?")
    print("Start with customers who have no recorded complaint. The ranking gives equal "
          "weight to longer tenure, more purchases and a more recent purchase. "
          "Past campaign acceptance breaks ties.")
    print("Purchase counts combine online, catalog and store orders. CSV line numbers "
          "identify records because this export has no customer IDs.")
    for row in ranked[:10]:
        response = {0: "no", 1: "yes"}.get(row[RESPONSE], "unknown")
        print(f"  Line {row[LINE]:>4} | {row[PURCHASES]:>2} purchases | "
              f"{row[TENURE]:,} days as a customer | {row[RECENCY]:>2} days since last "
              f"purchase | accepted last campaign: {response}")

    print("\nCustomer types and outreach plans")
    print(f"Across all {len(customers.rows):,} customers: {profile(customers.rows)}.")
    print("Campaign acceptance describes past behavior. Test outreach on a small group "
          "before committing the budget.")
    if len(complete) < len(customers.rows):
        print(f"Rankings and segments use the {len(complete):,} records with complete purchase, "
              "tenure, recency and complaint data.")
    # Use buying behavior for splits and the customer goals to choose those splits.
    customers.x = [customers.cols[at] for at in range(len(FEATURES))]
    ezr.the.Leaf = max(1, len(complete) // 5)
    tree = ezr.tree(customers, complete)
    for rows, rules in segments(customers, tree):
        description = " and ".join(rules)
        name, plan = PLANS.get(rules, ("Shoppers matching this profile",
                                      "Compare a small mail test with a group you leave uncontacted."))
        print(f"  {name} ({len(rows):,})")
        print(f"    Who fits: {description}")
        print(f"    {profile(rows)}")
        print(f"    Plan: {plan}")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
