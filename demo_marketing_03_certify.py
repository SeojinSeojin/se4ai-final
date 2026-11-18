"""Compare shopping habits and campaign response across customer groups."""

from pathlib import Path
from statistics import quantiles

import ezr


def compare(columns, group_field, belongs, field, label, percent=False):
    groups = ([], [])
    for group, outcome in zip(columns[group_field], columns[field]):
        if "?" not in (group, outcome):
            groups[0 if belongs(group) else 1].append(outcome)
    first, second = groups
    if min(len(first), len(second)) < 2:
        print(f"  {label}: too few records to compare.")
        return 0

    averages = [ezr.mid(ezr.adds(values)) for values in groups]
    value_format = ".1%" if percent else ",.1f"
    different = not ezr.same(first, second)
    finding = "clear difference" if different else "no clear difference"
    print(f"  {label}: {averages[0]:{value_format}} vs. {averages[1]:{value_format}} "
          f"({len(first):,} vs. {len(second):,} customers, {finding}).")
    return (1 if averages[0] > averages[1] else -1) if different else 0


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    columns = dict(zip(source.names, zip(*source.rows)))

    print("Do families with teenagers really shop differently?")
    print("  Averages for households with teens vs. all households without teens:")
    differences = []
    for field, label in (
        ("NUMDEALSPURCHASES+", "Purchases using a deal"),
        ("NUMWEBPURCHASES+", "Online purchases"),
        ("NUMCATALOGPURCHASES+", "Catalog purchases"),
        ("NUMSTOREPURCHASES+", "In-store purchases"),
        ("MNTTOTAL", "Total spending"),
    ):
        differences.append(
            compare(columns, "TEENHOME", lambda teens: teens > 0, field, label)
        )
    print("  Yes, shopping habits differed." if any(differences)
          else "  These measures show no clear difference in shopping habits.")

    print("\nDo our big wine buyers really respond to campaigns more than everyone else?")
    wine_spend = [value for value in columns["MNTWINES"] if value != "?"]
    cutoff = quantiles(wine_spend, method="inclusive")[2]
    print(f"  Big wine buyers spent {cutoff:g} or more on wine, roughly the top quarter.")
    print("  Response rates for big wine buyers vs. everyone else with recorded wine spending:")
    higher_response = compare(
        columns, "MNTWINES", lambda spend: spend >= cutoff,
        "RESPONSE+", "Accepted the recorded offer", percent=True,
    )
    columns["AcceptedEarlier"] = [
        "?" if count == "?" else int(count > 0)
        for count in columns["ACCEPTEDCMPOVERALL"]
    ]
    earlier_response = compare(
        columns, "MNTWINES", lambda spend: spend >= cutoff,
        "AcceptedEarlier", "Accepted at least one of five earlier offers", percent=True,
    )
    if higher_response > 0 and earlier_response > 0:
        print("  Yes. Big wine buyers accepted offers at higher rates in both comparisons.")
    elif higher_response > 0:
        print("  Yes. Big wine buyers accepted the recorded offer at a higher rate.")
    else:
        print("  The recorded offer shows no clear evidence of a higher acceptance rate.")
    print("  These rates describe past offers. A test campaign would measure the effect of outreach.")


if __name__ == "__main__":
    main()
