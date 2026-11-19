"""Compare campaign nonresponders and frequent website visitors."""

from statistics import quantiles

import ezr
from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_03_certify import SHOPPING, known_values


VISITS = "NUMWEBVISITSMONTH+"
PROFILE = (
    ("Wine spend", "MNTWINES"),
    ("Days since last purchase", "RECENCY"),
    ("Previous campaigns accepted", "ACCEPTEDCMPOVERALL"),
    ("Income", "INCOME"),
    ("Young children at home", "KIDHOME"),
)


def average(rows, at):
    return ezr.adds(known_values(rows, at)).mu


def compare(left, right, columns, measures, left_label, right_label):
    print(f"  {'Average per customer':29} {left_label:>15} {right_label:>15}")
    for label, name in measures:
        a, b = (average(group, columns[name]) for group in (left, right))
        print(f"  {label:29} {a:15,.2f} {b:15,.2f}")


def main():
    source = ezr.csv(str(DATA))
    columns = {name: at for at, name in enumerate(next(source))}
    rows = list(source)
    response = columns["RESPONSE+"]
    ignored = [row for row in rows if row[response] == 0]
    replied = [row for row in rows if row[response] == 1]

    print("What do customers who ignored our last campaign have in common?")
    print(f"  {len(ignored):,} of {len(ignored) + len(replied):,} customers with a "
          "recorded outcome did not respond.")
    compare(ignored, replied, columns, PROFILE, "No response", "Responded")

    print("  Nonresponders had gone longer since their last purchase, spent less")
    print("  on wine, and had accepted fewer earlier offers on average.")

    visits, web = columns[VISITS], columns[CHANNELS[0]]
    known = [row for row in rows if "?" not in (row[visits], row[web])]
    visit_cutoff = quantiles(known_values(known, visits), n=4, method="inclusive")[-1]
    purchase_cutoff = quantiles(known_values(known, web), n=4, method="inclusive")[0]
    frequent = [row for row in known if row[visits] >= visit_cutoff]
    low = [row for row in frequent if row[web] <= purchase_cutoff]
    higher = [row for row in frequent if row[web] > purchase_cutoff]

    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    print(f"  Among {len(frequent):,} customers with at least {visit_cutoff:g} monthly "
          f"visits, {len(low):,} had {purchase_cutoff:g} or fewer recorded online purchases.")
    print("  The cutoffs come from the top quarter of visits and bottom quarter")
    print("  of online purchases, including ties at each cutoff.")
    compare(low, higher, columns, (*SHOPPING, ("Income", "INCOME")),
            "Few web orders", "More web orders")
    print("  Frequent visitors with few web orders also bought less in stores")
    print("  and by catalog, and had lower average incomes. The pattern points")
    print("  to lighter shopping overall. The reason for any visit is unknown.")
    print("  Visits are monthly. The file gives no matching purchase window or")
    print("  evidence of what customers did on the site or why they left.")


if __name__ == "__main__":
    main()
