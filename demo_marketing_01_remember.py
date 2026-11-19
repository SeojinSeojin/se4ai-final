"""Print a contact shortlist and customer groups for the marketing team."""

from itertools import chain
from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
FEATURES = {
    "MNTTOTAL": "Total spend",
    "MNTWINES": "Wine spend",
    "RECENCY": "Days since last purchase",
}


def segment_rules(node, names, rules=()):
    if not node.kids:
        yield node, ", ".join(rules)
        return
    label = FEATURES[names[node.at]]
    for child, operator in zip(node.kids, ("≤", ">")):
        yield from segment_rules(child, names, (*rules, f"{label} {operator} {node.v:g}"))


def main():
    source = ezr.csv(str(DATA))
    columns = {name: index for index, name in enumerate(next(source))}
    names = [*FEATURES, "Purchases+", "CustomerDays+", "Complaint-", "Response+"]
    records = []
    for line, row in enumerate(source, start=2):
        purchases = [row[columns[name]] for name in CHANNELS]
        records.append((line, [
            *(row[columns[name]] for name in FEATURES),
            "?" if "?" in purchases else sum(purchases),
            row[columns["CUSTOMER_DAYS+"]],
            row[columns["COMPLAIN-"]],
            row[columns["RESPONSE+"]],
        ]))

    purchases, tenure, complaint, response = range(len(FEATURES), len(names))
    eligible = [(line, row) for line, row in records
                if row[complaint] == 0 and "?" not in (row[purchases], row[tenure])]
    ranking = ezr.Tbl(chain([["Purchases+", "CustomerDays+"]],
                            ([row[purchases], row[tenure]] for _, row in eligible)))
    best = sorted(zip(eligible, ranking.rows), key=lambda pair: ezr.ydist(ranking, pair[1]))

    print("Who are our best customers?")
    print("Start with these customers with no recorded complaint. The ranking gives equal")
    print("weight to purchase count (web, catalog and store) and time as a customer.")
    print("Use the CSV line to look up a record. The file has no customer IDs.")
    print(f"{'CSV line':>8}  {'Purchases':>9}  {'Customer days':>13}  Last campaign")
    shortlist = best[:10]
    for (line, row), _ in shortlist:
        replied = {0: "No response", 1: "Responded"}.get(row[response], "Unknown")
        print(f"{line:>8}  {row[purchases]:>9}  {row[tenure]:>13}  {replied}")

    replies = sum(row[response] == 1 for (_, row), _ in shortlist)
    print(f"\n{replies} of these {len(shortlist)} customers responded to the last campaign.")

    print("\nCustomer groups for mail and phone planning")
    print("Groups use spending and days since last purchase to find customers with")
    print("similar purchase counts and tenure. Campaign response rates are historical.")
    # Fit with known goals, then assign every customer through the same rules.
    segment_names = [*names[:complaint], "ComplaintX", "ResponseX"]
    training = ezr.Tbl(chain([segment_names], (row for _, row in records
                                              if "?" not in row[purchases:complaint])))
    ezr.the.update(Leaf=(len(training.rows) + 4) // 5, Cuts=8)
    tree = ezr.tree(training, training.rows)
    groups = list(segment_rules(tree, training.names))
    members = {id(node): [] for node, _ in groups}
    for _, row in records:
        members[id(ezr.leaf(tree, row))].append(row)

    overall = ezr.mids(ezr.Tbl(chain([names], (row for _, row in records))))
    for node, rule in groups:
        segment = ezr.Tbl(chain([names], members[id(node)]))
        avg = ezr.mids(segment)
        if avg[response] >= overall[response] and avg[purchases] >= overall[purchases]:
            label, plan = "Frequent buyers with higher campaign response", "Prioritize for a small phone test."
        elif avg[purchases] >= overall[purchases]:
            label, plan = "Frequent buyers", "Test a targeted mail offer."
        elif avg[tenure] >= overall[tenure]:
            label, plan = "Long-standing occasional buyers", "Try a low-cost mail offer."
        else:
            label, plan = "Occasional buyers", "Defer phone outreach."
        print(f"\n{label} ({len(segment.rows):,} customers)")
        print(f"  {rule or 'All customers'}")
        print(f"  Averages: {avg[purchases]:.1f} purchases, {avg[tenure]:,.0f} customer days")
        print(f"  {avg[response]:.0%} responded to the last campaign. {plan}")


if __name__ == "__main__":
    main()
