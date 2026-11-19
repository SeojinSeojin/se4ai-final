"""Compare shopping and campaign response across customer groups."""

from math import sqrt
from statistics import mean, quantiles, variance

from demo_marketing_01_remember import CHANNELS, RESPONSE, read_customers


def split(customers, field, cutoff):
    """Return customers at or above the cutoff and customers below it."""
    above, below = [], []
    for customer in customers:
        value = customer[field]
        if value is not None:
            (above if value >= cutoff else below).append(customer)
    return above, below


def compare(groups, field, label, *, rate=False, any_positive=False):
    samples = [
        [float(c[field] > 0) if any_positive else c[field]
         for c in group if c[field] is not None]
        for group in groups
    ]
    first, second = samples
    if not first or not second:
        print(f"  {label}: too few known values to compare.")
        return
    a, b = mean(first), mean(second)
    scale = 100 if rate else 1
    value_format = ".1%" if rate else ",.2f"
    difference = (a - b) * scale
    unit = " percentage points" if rate else ""
    details = f"difference {difference:+,.2f}{unit}"
    if min(len(first), len(second)) > 1:
        margin = 1.96 * scale * sqrt(
            variance(first) / len(first) + variance(second) / len(second)
        )
        details += f", 95% interval {difference - margin:+,.2f} to {difference + margin:+,.2f}"
    print(f"  {label}: {a:{value_format}} vs {b:{value_format}} ({details})")


def main():
    customers = [customer for _, customer in read_customers()]
    teens = split(customers, "TEENHOME", 1)
    print("Do families with teenagers really shop differently?")
    print("Yes. Customers with teens at home bought more often online and less often")
    print("by catalog, and spent less. The difference in total purchase counts was unclear.")
    print(f"With teens ({len(teens[0]):,}) vs all customers without teens ({len(teens[1]):,}).")
    for label, channel in zip(("Online", "Catalog", "In-store"), CHANNELS):
        compare(teens, channel, f"{label} purchases per customer")
    compare(teens, "purchases", "Total purchases per customer")
    compare(teens, "MNTTOTAL", "Recorded spend per customer")

    cutoff = quantiles(
        [c["MNTWINES"] for c in customers if c["MNTWINES"] is not None],
        method="inclusive",
    )[2]
    wine = split(customers, "MNTWINES", cutoff)
    print("\nDo our big wine buyers really respond to campaigns more than everyone else?")
    print("Yes. The biggest wine buyers responded more often to the recorded campaign")
    print("and were more likely to have accepted at least one earlier campaign.")
    print(f"Top quarter by recorded wine spend ({cutoff:,.2f} or more, including ties)")
    print(f"compared with other wine-spend records ({len(wine[0]):,} vs {len(wine[1]):,} customers).")
    compare(wine, RESPONSE, "Recorded campaign response", rate=True)
    compare(wine, "ACCEPTEDCMPOVERALL", "Accepted at least one earlier campaign",
            rate=True, any_positive=True)
    print("\nThe approximate 95% intervals show uncertainty in the group differences.")
    print("These comparisons describe past behavior. The lift from paid outreach is unknown.")


if __name__ == "__main__":
    main()
