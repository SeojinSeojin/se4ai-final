"""A customer shortlist and four contact segments for the marketing team."""

from collections import Counter
from pathlib import Path
from statistics import mean, median

import ezr


PURCHASE_COLUMNS = (
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
)


def load_customers():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    rows = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(rows))}
    yield ["Purchases+", "Tenure+", "Complaints-", "Recency", "Wine", "Response"]
    for row in rows:
        purchases = [row[columns[name]] for name in PURCHASE_COLUMNS]
        yield [
            sum(purchases) if "?" not in purchases else "?",
            row[columns["CUSTOMER_DAYS+"]],
            row[columns["COMPLAIN-"]],
            row[columns["RECENCY"]],
            row[columns["MNTWINES"]],
            row[columns["RESPONSE+"]],
        ]


def print_shortlist(customers):
    # Screen on complaints, then give purchase activity and tenure equal weight.
    eligible = [
        (record, row) for record, row in enumerate(customers.rows, start=1)
        if row[2] == 0 and "?" not in row[:2]
    ]
    goals = ezr.Tbl([["Purchases+", "Tenure+"], *(row[:2] for _, row in eligible)])
    ranked = sorted(eligible, key=lambda customer: ezr.ydist(goals, customer[1][:2]))
    print("Who are our best customers?")
    print("Start with these frequent buyers with long tenure and zero recorded complaints.")
    print("Purchase count and tenure carry equal weight after scaling.")
    print("Record numbers count from the first data row. The file has no customer IDs.")
    print(f"{'Record':>8} {'Purchases':>10} {'Tenure (days)':>14} {'Last campaign':>15}")
    for record, row in ranked[:10]:
        response = {0: "No", 1: "Yes"}.get(row[5], "Unknown")
        print(f"{record:>8} {row[0]:>10} {row[1]:>14} {response:>15}")
    print("Purchase counts add web, catalog and store orders. Deal orders are left out")
    print("of that sum because they may already be counted in those channels.")
    print()


def average(rows, column, percent=False):
    values = [row[column] for row in rows if row[column] != "?"]
    if not values:
        return "unknown"
    value = mean(values)
    return f"{value:.1%}" if percent else f"{value:,.1f}"


def print_segments(customers):
    complete = [row for row in customers.rows if row[0] != "?" and row[3] != "?"]
    purchase_cutoff = median(row[0] for row in complete)
    recency_cutoff = median(row[3] for row in complete)
    plans = {
        (True, True): ("Active regulars", "Give this group first priority for relevant offers."),
        (True, False): ("Lapsed regulars", "Test a win-back offer on a small sample."),
        (False, True): ("Occasional shoppers", "Test a low-cost offer to encourage a repeat shop."),
        (False, False): ("Quiet shoppers", "Put these customers last in the paid contact queue."),
    }
    groups = {key: [] for key in plans}
    unclassified = Counter()
    for row in customers.rows:
        if row[0] == "?" or row[3] == "?":
            unclassified["missing purchase count or recency"] += 1
        else:
            groups[row[0] >= purchase_cutoff, row[3] <= recency_cutoff].append(row)

    print("What customer types should we plan for?")
    print(f"Regulars made at least {purchase_cutoff:g} purchases. Recent shoppers")
    print(f"last bought within {recency_cutoff:g} days. Both cutoffs are dataset medians.")
    for key, (name, action) in plans.items():
        rows = groups[key]
        print(f"\n{name} ({len(rows):,} customers, {len(rows) / len(customers.rows):.1%})")
        print(f"  Averages are {average(rows, 0)} purchases, {average(rows, 3)} days since")
        print(f"  last purchase, and {average(rows, 4)} spent on wine per customer.")
        print(f"  Last campaign acceptance was {average(rows, 5, percent=True)}.")
        print(f"  {action}")
    for reason, count in unclassified.items():
        print(f"\nUnclassified customers with {reason}: {count:,}.")
    print("\nCampaign acceptance and tenure describe past behavior.")
    print("Use a small test before committing the mail and phone budget.")


def main():
    customers = ezr.Tbl(load_customers())
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
