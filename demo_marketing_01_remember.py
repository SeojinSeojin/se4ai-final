"""Summarize customer purchase and campaign history for Sam."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMSTOREPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+")
TENURE = "CUSTOMER_DAYS+"
RESPONSE = "RESPONSE+"
COMPLAINT = "COMPLAIN-"

PLANS = {
    "Overdue shoppers": "Try a small win-back mailing before committing phone time.",
    "Occasional shoppers": "Use low-cost offers and reserve phone time for stronger buyers.",
    "Store regulars": "Mail an offer they can redeem in store.",
    "Online regulars": "Put an easy-to-redeem web offer in the mail for proven responders.",
    "Catalog regulars": "Test a targeted catalog mailing with these frequent catalog buyers.",
    "Mixed-channel regulars": "Test one offer redeemable across channels.",
    "Incomplete purchase history": "Check their records before spending on outreach.",
}


def customers(path=DATA):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        headers = next(reader)
        for line, values in enumerate(reader, start=2):
            yield line, {
                name: None if value == "?" else float(value) if name[0].isupper() else value
                for name, value in zip(headers, values)
                if not name.endswith("X")
            }


def purchases(row):
    counts = [row[column] for column in CHANNELS]
    return sum(counts) if None not in counts else None


def segment(row, purchase_cutoff, recency_cutoff):
    count, recency = purchases(row), row["RECENCY"]
    if count is None or recency is None:
        return "Incomplete purchase history"
    if recency >= recency_cutoff:
        return "Overdue shoppers"
    if count < purchase_cutoff:
        return "Occasional shoppers"
    counts = [row[column] for column in CHANNELS]
    if counts.count(max(counts)) > 1:
        return "Mixed-channel regulars"
    return ("Store regulars", "Online regulars", "Catalog regulars")[counts.index(max(counts))]


def summarize(rows, value, units, average=median):
    known = [result for row in rows if (result := value(row)) is not None]
    return format(average(known), units) if known else "unknown"


def main():
    records = list(customers())
    eligible = [
        (line, row) for line, row in records
        if row[COMPLAINT] == 0 and row[TENURE] is not None and purchases(row) is not None
    ]
    tenure_scale = max(row[TENURE] for _, row in eligible) or 1
    purchase_scale = max(purchases(row) for _, row in eligible) or 1

    def priority(record):
        _, row = record
        score = row[TENURE] / tenure_scale + purchases(row) / purchase_scale
        return (score, row[RESPONSE] == 1)

    print("1. Best customers for the limited mail and phone budget")
    print("Among customers with zero recorded complaints, tenure and purchase count get equal weight")
    print("after scaling each to the highest observed value in that group.")
    print("Purchases combine store, web and catalog counts. Web visits and deal counts are separate.")
    print("Start paid outreach with past responders on the shortlist.")
    print("CSV lines include the header as line 1. Campaign response refers to the recorded campaign.")
    print(f"{'CSV line':>8}  {'Days as customer':>16}  {'Purchases':>9}  Campaign response")
    for line, row in sorted(eligible, key=priority, reverse=True)[:10]:
        response = {0: "No", 1: "Yes"}.get(row[RESPONSE], "Unknown")
        print(f"{line:8}  {row[TENURE]:16.0f}  {purchases(row):9.0f}  {response}")

    print("\n2. Customer types and how to reach them")
    counts = [count for _, row in records if (count := purchases(row)) is not None]
    purchase_cutoff = median(counts)
    recency_cutoff = quantiles(
        [row["RECENCY"] for _, row in records if row["RECENCY"] is not None],
        n=4, method="inclusive",
    )[2]
    print(f"Overdue means {recency_cutoff:g} or more days since the last purchase.")
    print(f"Among the rest, regulars have at least {purchase_cutoff:g} purchases and are grouped")
    print("by the channel they used most. Ties go into the mixed-channel group.")
    groups = defaultdict(list)
    for _, row in records:
        groups[segment(row, purchase_cutoff, recency_cutoff)].append(row)
    for name, plan in PLANS.items():
        rows = groups[name]
        if not rows:
            continue
        typical_count = summarize(rows, purchases, "g")
        typical_wine = summarize(rows, lambda row: row["MNTWINES"], ",g")
        response = summarize(rows, lambda row: row[RESPONSE], ".0%", mean)
        print(f"\n{name} ({len(rows):,} customers, {len(rows) / len(records):.0%})")
        print(f"  Median purchases {typical_count} | Median wine spend {typical_wine}"
              f" | Campaign response {response}")
        print(f"  {plan}")


if __name__ == "__main__":
    main()
