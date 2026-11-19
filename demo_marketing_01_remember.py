"""Print a customer shortlist and profiles for campaign planning."""

from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
FEATURES = {
    "RECENCY": "Days since last purchase",
    "MNTWINES": "Wine spend",
    "MNTTOTAL": "Total spend",
    "NUMWEBVISITSMONTH+": "Monthly website visits",
}


def customer_table():
    source = ezr.csv(str(DATA))
    columns = {name: i for i, name in enumerate(next(source))}

    def rows():
        yield ["CsvLineX", *FEATURES.values(), "Purchases+", "Tenure+",
               "Response+", "ComplaintsX"]
        for line, row in enumerate(source, start=2):
            counts = [row[columns[name]] for name in CHANNELS]
            purchases = "?" if "?" in counts else sum(counts)
            yield [line, *(row[columns[name]] for name in FEATURES), purchases,
                   row[columns["CUSTOMER_DAYS+"]], row[columns["RESPONSE+"]],
                   row[columns["COMPLAIN-"]]]

    return ezr.Tbl(rows())


def segments(table, node, rules=()):
    if not node.kids:
        yield rules, node.rows
        return
    for child, operator in zip(node.kids, ("≤", ">")):
        prefix = f"{table.names[node.at].lower()} {operator} "
        other_rules = tuple(rule for rule in rules if not rule.startswith(prefix))
        yield from segments(table, child, (*other_rules, f"{prefix}{node.v}"))


def main():
    table = customer_table()
    eligible = [row for row in table.rows if row[-1] == 0 and "?" not in row[-4:-1]]
    print("Who should get the first calls or mailings?")
    print("Start with these customers. All have zero recorded complaints.")
    print("The ranking balances purchase count and tenure, with past campaign")
    print("response breaking ties. Purchases are web, catalog and store combined.")
    print("CSV line is the lookup reference because the file has no customer ID.")
    print(f"{'CSV line':>8}  {'Purchases':>9}  {'Tenure (days)':>13}  {'Responded before'}")

    # Score just the two requested loyalty and frequency measures.
    ranking = ezr.Tbl([["Purchases+", "Tenure+"], *(row[-4:-2] for row in eligible)])
    best = sorted(eligible, key=lambda row: (ezr.ydist(ranking, row[-4:-2]), -row[-2]))
    for row in best[:10]:
        print(f"{row[0]:>8}  {row[-4]:>9}  {row[-3]:>13}  {'Yes' if row[-2] else 'No'}")

    complete = [row for row in table.rows if "?" not in row[1:]]
    print("\nWhat customer types should we plan for?")
    if len(complete) < len(table.rows):
        print(f"Profiles cover {len(complete):,} of {len(table.rows):,} customers "
              "with complete records for the measures used.")
    profiles = ezr.clone(table, complete)
    ezr.the.Leaf = max(1, len(complete) // 5)
    groups = list(segments(profiles, ezr.tree(profiles, profiles.rows)))
    overall = ezr.mids(profiles)
    purchases, tenure, response = (col.at for col in profiles.y)
    for rules, members in groups:
        group = ezr.mids(ezr.clone(profiles, members))
        frequent = group[purchases] >= overall[purchases]
        if frequent:
            high_wine = any(rule.startswith("wine spend >") for rule in rules)
            name = ("Frequent, wine-focused shoppers" if high_wine
                    else "Frequent shoppers with lower wine spend")
        else:
            name = ("Occasional, longer-tenured shoppers" if group[tenure] >= overall[tenure]
                    else "Occasional, shorter-tenured shoppers")
        print(f"\n{name} — {len(members):,} customers")
        print("  Who fits? " + " and ".join(rules))
        print(f"  Average {group[purchases]:.1f} purchases and {group[tenure]:.0f} days "
              f"as a customer. {group[response]:.0%} responded to the recorded campaign.")
        if group[response] >= overall[response]:
            print("  Try a small call or mail campaign and track sales.")
        elif frequent:
            print("  Try an inexpensive loyalty offer before spending on calls.")
        else:
            print("  Try a low-cost promotion and save calls for stronger responders.")

    print(f"\nOverall campaign response was {overall[response]:.0%}. "
          "These figures describe past behavior.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
