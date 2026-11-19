"""Show Sam the reasons for a contact shortlist using historical lookalikes."""

from math import ceil
from pathlib import Path
from random import Random
from statistics import mean, median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
NEIGHBORS = 15
CONTACT_SHARE = 0.10
PROFILE_FIELDS = {
    "RECENCY": "days since last purchase",
    "MNTTOTAL": "total grocery and wine spend",
    "MNTWINES": "wine spend",
    "ACCEPTEDCMPOVERALL": "earlier campaign offers accepted",
}
PURCHASE_FIELDS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def summarize_history(neighbors, columns):
    """Use observed outcomes only, with missing values omitted."""
    responses = [row[columns["RESPONSE+"]] for _, row in neighbors
                 if row[columns["RESPONSE+"]] in (0, 1)]
    purchases = []
    tenure = []
    for _, row in neighbors:
        counts = [row[columns[name]] for name in PURCHASE_FIELDS]
        if "?" not in counts:
            purchases.append(sum(counts))
        days = row[columns["CUSTOMER_DAYS+"]]
        if days != "?":
            tenure.append(days)
    return (
        sum(responses), len(responses),
        mean(purchases) if purchases else float("-inf"),
        mean(tenure) if tenure else float("-inf"),
    )


def response_label(value):
    return {0: "did not respond", 1: "responded"}.get(value, "response unknown")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    columns = {name: at for at, name in enumerate(header)}
    # The file has no customer ID. Use the 1-based data record number.
    unique_records = {}
    for record, row in enumerate(source, start=1):
        unique_records.setdefault(tuple(row), (record, row))
    records = list(unique_records.values())
    Random(42).shuffle(records)
    split = len(records) // 5
    candidates, history = records[:split], records[split:]

    # Match only on information available before the campaign being assessed.
    # Mark all other columns as ignored in ezr's distance table.
    profiles = ezr.Tbl([
        [name if name in PROFILE_FIELDS else name + "X" for name in header],
        *(row for _, row in history),
    ])
    medians = {}
    for name in PROFILE_FIELDS:
        at = columns[name]
        values = [row[at] for _, row in history if row[at] != "?"]
        medians[name] = median(values) if values else "?"

    ranked = []
    for record, row in candidates:
        neighbors = sorted(
            history, key=lambda past: (ezr.xdist(profiles, row, past[1]), past[0])
        )[:NEIGHBORS]
        yes, known, purchases, tenure = summarize_history(neighbors, columns)
        rate = yes / known if known else -1
        ranked.append(((rate, purchases, tenure, -record), record, row, neighbors, yes, known))

    ranked.sort(reverse=True)
    budget = ceil(len(candidates) * CONTACT_SHARE)
    shortlist = [item for item in ranked if item[5]][:budget]

    print("Who should get the next mail or phone contact?")
    print(f"Example budget: {budget} of {len(candidates)} customers.")
    print("Customer numbers refer to CSV data rows. Identical rows are counted once.")
    print(f"Each customer is matched to {NEIGHBORS} customers from a separate historical group")
    print("using purchase recency, total spend, wine spend and earlier offers accepted.")
    print("We rank by how often those customers responded. Ties favor more purchases")
    print("and then longer customer relationships. Tenure is the only clue here about staying.")

    print("\nCONTACT — examples from the top of the list")
    for _, record, row, neighbors, yes, known in shortlist[:3]:
        print(f"\nCustomer {record}: {yes} of {known} lookalikes with known outcomes responded.")
        for name, label in PROFILE_FIELDS.items():
            print(f"  {label.capitalize()}: {row[columns[name]]}")
        print("  Three closest historical customers (recency days / total spend / wine spend / earlier offers):")
        for past_record, past in neighbors[:3]:
            profile = " / ".join(str(past[columns[name]]) for name in PROFILE_FIELDS)
            print(f"    Customer {past_record}: {profile} — {response_label(past[columns['RESPONSE+']])}")

    print("\nSKIP THIS ROUND — examples from the bottom of the list")
    if shortlist:
        cutoff = shortlist[-1]
        print(f"At this budget, the last customer selected had {cutoff[4]} of {cutoff[5]}")
        print("lookalikes respond. Here are customers with much weaker evidence.")
    for _, record, row, _, yes, known in reversed(ranked[len(shortlist):][-3:]):
        reason = (f"only {yes} of {known} lookalikes with known outcomes responded"
                  if known else "none of the lookalikes had a recorded response outcome")
        print(f"\nCustomer {record}: spend the contact budget elsewhere because {reason}.")
        for name, label in PROFILE_FIELDS.items():
            value = row[columns[name]]
            typical = medians[name]
            if value != "?" and typical != "?" and value != typical:
                print(f"  {label.capitalize()}: {value:g} versus a historical median of {typical:g}.")


if __name__ == "__main__":
    main()
