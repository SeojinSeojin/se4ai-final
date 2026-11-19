"""Rank customers and describe shopping segments using the marketing CSV."""

import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES")
FEATURES = ("purchases", "spend", "tenure", "recency", "store share", "catalog share")


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        headers = [name.strip() for name in next(reader)]
        customers = []
        for record, row in enumerate(reader, start=1):
            if len(row) != len(headers):
                raise ValueError(f"Data row {record} has the wrong number of fields")
            customer = {"record": record}
            for header, raw in zip(headers, row):
                if header.endswith("X"):
                    continue
                name = header.rstrip("+-")
                value = raw.strip()
                customer[name] = (
                    None if value in ("", "?")
                    else float(value) if name[0].isupper()
                    else value
                )
            channels = [customer[name] for name in CHANNELS]
            purchases = None if None in channels else sum(channels)
            customer.update({
                "purchases": purchases,
                "spend": customer["MNTTOTAL"],
                "tenure": customer["CUSTOMER_DAYS"],
                "recency": customer["RECENCY"],
                "store share": channels[2] / purchases if purchases else None,
                "catalog share": channels[1] / purchases if purchases else None,
            })
            customers.append(customer)
    return customers


def percentile_scores(values):
    """Map known values to 0–1 ranks, assigning ties the average rank."""
    ordered = sorted(value for value in values if value is not None)
    scores = {}
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end] == ordered[start]:
            end += 1
        scores[ordered[start]] = (
            (start + end - 1) / (2 * (len(ordered) - 1)) if len(ordered) > 1 else 0.5
        )
        start = end
    return scores


def show_shortlist(customers, scales):
    eligible = [
        c for c in customers
        if c["COMPLAIN"] == 0 and c["tenure"] is not None and c["purchases"] is not None
    ]

    def priority(c):
        return fmean(scales[key][c[key]] for key in ("tenure", "purchases"))

    eligible.sort(key=lambda c: (
        -priority(c),
        c["RESPONSE"] != 1,
        c["recency"] if c["recency"] is not None else float("inf"),
        c["record"],
    ))
    print("1. Best customers to contact first")
    print(f"{len(eligible):,} customers have zero recorded complaints and known tenure and purchase counts.")
    print("The shortlist gives equal weight to tenure and purchase count relative to other customers.")
    print("A previous campaign response and a more recent purchase break ties, in that order.")
    print("Purchase count adds web, catalog, and store purchases.")
    print("Data row counts from 1 below the header and identifies the record in this CSV.")
    if eligible:
        print(f"{'Data row':>8}  {'Tenure (days)':>13}  {'Purchases':>9}  {'Days since buy':>14}  Prior response")
        for c in eligible[:10]:
            response = {0: "No", 1: "Yes"}.get(c["RESPONSE"], "Unknown")
            recency = "Unknown" if c["recency"] is None else f"{c['recency']:g}"
            print(f"{c['record']:8d}  {c['tenure']:13.0f}  {c['purchases']:9.0f}  {recency:>14}  {response}")


def squared_distance(point, center):
    return sum((value - average) ** 2 for value, average in zip(point, center))


def segment(points, count=4):
    """Fit k-means with several reproducible starting points."""
    rng = random.Random(42)
    distinct = list(dict.fromkeys(points))
    count = min(count, len(distinct))
    best_loss = float("inf")
    best_assignment = []
    for _ in range(8):
        centers = rng.sample(distinct, count)
        previous = None
        for _ in range(60):
            distances = [[squared_distance(p, center) for center in centers] for p in points]
            assignment = [min(range(count), key=row.__getitem__) for row in distances]
            loss = sum(row[group] for row, group in zip(distances, assignment))
            if len(set(assignment)) == count and loss < best_loss:
                best_loss, best_assignment = loss, assignment
            if assignment == previous:
                break
            previous = assignment
            members = defaultdict(list)
            for point, group in zip(points, assignment):
                members[group].append(point)
            centers = [
                tuple(map(fmean, zip(*members[group]))) if members[group] else center
                for group, center in enumerate(centers)
            ]
    return best_assignment


def typical(customers, key):
    known = [c[key] for c in customers if c[key] is not None]
    return f"{median(known):,.0f}" if known else "unknown"


def rate(customers, key):
    known = [c[key] for c in customers if c[key] is not None]
    return f"{fmean(known):.1%}" if known else "unknown"


def show_segments(customers, scales):
    print("\n2. Customer types and how to use the contact budget")
    print("Groups reflect purchase count, spending, tenure, recency, and store and catalog shares.")
    print("Each measure uses relative ranks. Missing measures use the middle rank.")
    print(f"Overall prior-response rate: {rate(customers, 'RESPONSE')}. Rates describe past campaigns.")
    points = [tuple(scales[key].get(c[key], 0.5) for key in FEATURES) for c in customers]
    groups = defaultdict(list)
    for customer, group in zip(customers, segment(points)):
        groups[group].append(customer)

    for number, members in enumerate(
        sorted(groups.values(), key=lambda group: fmean(scales["purchases"].get(c["purchases"], 0.5) for c in group), reverse=True),
        start=1,
    ):
        ranks = {key: fmean(scales[key].get(c[key], 0.5) for c in members) for key in FEATURES}
        if ranks["purchases"] >= 0.6:
            if ranks["catalog share"] > ranks["store share"]:
                if ranks["tenure"] >= 0.5:
                    name = "Longtime catalog regulars"
                    plan = "Start with a wine and grocery mailer. Test calls with prior responders."
                else:
                    name = "Newer catalog regulars"
                    plan = "Test a mailer that rewards their next catalog order."
            else:
                name = "Frequent store shoppers"
                plan = "Mail a store offer and reserve calls for top-ranked prior responders."
        elif ranks["recency"] >= 0.6:
            name = "Shoppers overdue for a visit"
            plan = "Test a small win-back mailing before committing more budget."
        elif ranks["tenure"] < 0.45:
            name = "Newer, lighter shoppers"
            plan = "Test a low-cost welcome offer that encourages a second visit."
        else:
            name = "Occasional shoppers"
            plan = "Use low-cost offers and keep phone spending for the shortlist."
        print(f"\n{number}. {name} — {len(members):,} customers ({len(members) / len(customers):.0%})")
        print(f"   Typical customer: {typical(members, 'purchases')} purchases, "
              f"{typical(members, 'spend')} in recorded spend, "
              f"{typical(members, 'tenure')} days as a customer, "
              f"{typical(members, 'recency')} days since last purchase.")
        print(f"   Prior response: {rate(members, 'RESPONSE')}. "
              f"Recorded complaint: {rate(members, 'COMPLAIN')}.")
        print(f"   {plan}")


def main():
    customers = load_customers()
    if not customers:
        print("The marketing file has no customer records.")
        return
    scales = {key: percentile_scores(c[key] for c in customers) for key in FEATURES}
    print(f"Customer contact priorities for {len(customers):,} records\n")
    show_shortlist(customers, scales)
    show_segments(customers, scales)


if __name__ == "__main__":
    main()
