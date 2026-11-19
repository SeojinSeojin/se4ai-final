"""Explain campaign non-response and low purchasing among frequent visitors."""

from pathlib import Path
from statistics import mean, quantiles

import ezr
from demo_marketing_03_certify import compare
from demo_marketing_04_flow import PURCHASES, RESPONSE


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    columns = {name: index for index, name in enumerate(source.names)}
    web, catalog, store = PURCHASES
    response = columns[RESPONSE]
    visits = columns["NUMWEBVISITSMONTH+"]
    online = columns[web]

    def show(group, measures):
        for name, label in measures:
            selected, others = compare(source.rows, group, columns[name])
            if selected and others:
                print(f"  {label} — {mean(selected):,.1f} vs {mean(others):,.1f}")

    def ignored(row):
        return {0: True, 1: False}.get(row[response])

    ignored_rows, responded_rows = compare(source.rows, ignored, response)
    total = len(ignored_rows) + len(responded_rows)
    print("What do customers who ignored the last campaign have in common?")
    print(f"{len(ignored_rows):,} of {total:,} customers with a recorded outcome "
          f"({len(ignored_rows) / total:.0%}) did not respond.")
    print("On average they had gone longer since their last purchase, bought less")
    print("by catalog, and spent less on wine. Store purchase counts were close.")
    print(f"Averages for {len(ignored_rows):,} non-responders vs "
          f"{len(responded_rows):,} responders")
    show(ignored, (
        ("RECENCY", "Days since last purchase"),
        (catalog, "Catalog purchases"),
        ("MNTWINES", "Recorded wine spend"),
        (store, "Store purchases"),
    ))

    print("\nWhy do some customers visit the website often but rarely buy?")
    known = [row for row in source.rows if "?" not in (row[visits], row[online])]
    visit_cutoff = quantiles([row[visits] for row in known], n=4, method="inclusive")[2]
    purchase_cutoff = quantiles([row[online] for row in known], n=4, method="inclusive")[0]

    def light_visitor(row):
        if "?" not in (row[visits], row[online]) and row[visits] >= visit_cutoff:
            return row[online] <= purchase_cutoff
        return None

    light, other = compare(source.rows, light_visitor, online)
    print(f"Among {len(light) + len(other):,} customers with at least {visit_cutoff:g} "
          f"website visits in the recorded month, {len(light):,} had "
          f"{purchase_cutoff:g} or fewer recorded online purchases.")
    print("The cutoffs use the upper quarter for visits and lower quarter for")
    print("online purchases across customers with both counts, including ties.")
    print("Averages for frequent visitors with few online purchases vs other frequent visitors")
    show(light_visitor, (
        ("NUMWEBVISITSMONTH+", "Website visits in the recorded month"),
        (web, "Online purchases"),
        (store, "Store purchases"),
        (catalog, "Catalog purchases"),
        ("INCOME", "Reported income"),
    ))
    print("They also bought less in stores and by catalog, suggesting lighter")
    print("shopping across channels. The records cannot tell us why they browsed")
    print("or whether anything stopped them from buying online.")
    print("Averages use known values. Purchase counts cover the recorded history.")


if __name__ == "__main__":
    main()
