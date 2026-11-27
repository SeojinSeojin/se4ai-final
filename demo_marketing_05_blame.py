"""Describe campaign nonresponders and frequent browsers who seldom buy."""

from statistics import quantiles

from demo_marketing_01_remember import read_customers
from demo_marketing_03_certify import compare


def show_averages(customers, group, in_group, measures):
    print("  Averages per customer, in the group order shown above:")
    for label, column, digits in measures:
        first, second, _, _, _, _ = compare(customers, group, in_group, column, 0.95)
        print(f"    {label}: {first:,.{digits}f} vs. {second:,.{digits}f}")


def main():
    customers = list(read_customers())
    campaign = [row for row in customers if row["RESPONSE"] in (0, 1)]
    ignored = sum(row["RESPONSE"] == 0 for row in campaign)
    print("What do customers who ignored the last campaign have in common?")
    print(f"  {ignored:,} of {len(campaign):,} customers ({ignored / len(campaign):.0%}) "
          "didn't accept the last campaign.")
    print(f"  Comparing those {ignored:,} customers with the {len(campaign) - ignored:,} "
          "who accepted:")
    show_averages(campaign, "RESPONSE", lambda value: value == 0, (
        ("Earlier campaign offers accepted", "ACCEPTEDCMPOVERALL", 2),
        ("Days since last purchase", "RECENCY", 0),
        ("Purchases across all channels", "purchases", 1),
    ))
    print("  The customers who passed on the offer had shopped less recently and")
    print("  accepted fewer earlier offers. Use those signals to prioritize paid outreach.")

    visits = "NUMWEBVISITSMONTH"
    visit_cutoff = quantiles([row[visits] for row in customers if row[visits] is not None],
                            method="inclusive")[2]
    purchase_cutoff = quantiles(
        [row["purchases"] for row in customers if row["purchases"] is not None],
        method="inclusive",
    )[0]
    browsers = [
        row for row in customers if row[visits] is not None
        and row[visits] >= visit_cutoff and row["purchases"] is not None
    ]
    light = sum(row["purchases"] <= purchase_cutoff for row in browsers)
    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    print(f"  Frequent visitors had {visit_cutoff:g} or more monthly visits (the upper")
    print(f"  quartile cutoff). Of those {len(browsers):,} visitors, {light:,} made")
    print(f"  {purchase_cutoff:g} or fewer purchases across web, catalog and stores")
    print("  (the lower quartile cutoff for all customers). Both cutoffs include ties.")
    print(f"  Comparing those {light:,} light buyers with the other "
          f"{len(browsers) - light:,} frequent visitors:")
    show_averages(browsers, "purchases", lambda value: value <= purchase_cutoff, (
        ("Monthly website visits", visits, 1),
        ("Online purchases", "NUMWEBPURCHASES", 1),
        ("In-store purchases", "NUMSTOREPURCHASES", 1),
        ("Catalog purchases", "NUMCATALOGPURCHASES", 1),
        ("Household income as recorded", "INCOME", 0),
    ))
    print("  They visit about as often and buy less across all three channels.")
    print("  Their lower incomes suggest price may be one factor. The records give")
    print("  no reason for an individual visit. A small online offer test could")
    print("  measure whether a discount brings in extra purchases before spending on calls.")
    print("\nEach comparison uses customers with recorded values for that measure.")


if __name__ == "__main__":
    main()
