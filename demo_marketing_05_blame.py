"""Describe campaign nonresponse and light buying among frequent web visitors."""

import csv
from statistics import pstdev, quantiles

from demo_marketing_01_remember import CHANNELS, DATA, number
from demo_marketing_02_guess import RESPONSE
from demo_marketing_03_certify import SHOPPING, compare
from demo_marketing_04_flow import TENURE, purchases


VISITS = "NUMWEBVISITSMONTH+"
PROFILE = (
    ("INCOME", "Household income"),
    ("KIDHOME", "Children at home"),
    ("TEENHOME", "Teens at home"),
    ("AGE", "Age in years"),
    (TENURE, "Days as a customer"),
    ("RECENCY", "Days since last purchase"),
    (VISITS, "Website visits last month"),
)
CAMPAIGN = (
    *PROFILE,
    *SHOPPING,
    ("ACCEPTEDCMPOVERALL", "Earlier campaign offers accepted"),
)


def show_differences(group, peers, fields, limit):
    differences = []
    for field, label in fields:
        first, second = (
            [row[field] for row in rows if row[field] is not None]
            for rows in (group, peers)
        )
        if min(len(first), len(second)) < 2:
            continue
        average, baseline, low, high = compare(first, second, len(fields))
        if low > 0 or high < 0:
            strength = abs(average - baseline) / pstdev(first + second)
            differences.append((strength, label, average, baseline))
    for _, label, average, baseline in sorted(differences, reverse=True)[:limit]:
        print(f"  {label} averaged {average:,.1f} vs. {baseline:,.1f}.")
    if not differences:
        print("  The measures checked showed no clear differences.")


def main():
    fields = {RESPONSE, *CHANNELS, *(field for field, _ in CAMPAIGN)}
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [
            {field: number(row, field) for field in fields}
            for row in csv.DictReader(source)
        ]

    ignored = [row for row in customers if row[RESPONSE] == 0]
    responded = [row for row in customers if row[RESPONSE] == 1]
    print("What do customers who ignored the last campaign have in common?")
    print(f"Among customers with a recorded result, {len(ignored):,} of "
          f"{len(ignored) + len(responded):,} did not accept the offer "
          f"and {len(responded):,} accepted it.")
    print("The biggest differences, with nonresponders shown first")
    show_differences(ignored, responded, CAMPAIGN, limit=5)

    visits = [row[VISITS] for row in customers if row[VISITS] is not None]
    complete = [row for row in customers if all(row[field] is not None for field in CHANNELS)]
    visit_cutoff = quantiles(visits, n=4, method="inclusive")[2]
    purchase_cutoff = quantiles(list(map(purchases, complete)), n=4, method="inclusive")[0]
    frequent = [row for row in complete if row[VISITS] is not None and row[VISITS] >= visit_cutoff]
    light = [row for row in frequent if purchases(row) <= purchase_cutoff]
    peers = [row for row in frequent if purchases(row) > purchase_cutoff]

    print("\nWhy do some frequent website visitors hardly ever buy?")
    print(f"Of {len(frequent):,} customers with at least {visit_cutoff:g} website visits "
          f"last month and known purchase counts, {len(light):,} made "
          f"{purchase_cutoff:g} or fewer recorded purchases across web, catalog and stores.")
    print("Those cutoffs use the upper quarter of monthly visits and the lower quarter "
          "of total purchases across the customer base, including ties at the cutoffs.")
    print("Compared with other frequent visitors, these light buyers looked different")
    show_differences(light, peers, PROFILE, limit=5)
    print("The export does not show what visitors came to do or why they left. "
          "Visits count activity in the last month, so these figures cannot measure "
          "how often a visit led to an order.")
    print("For mail and phone targeting, use purchase and campaign history alongside "
          "website activity. The comparisons use known values for each measure.")


if __name__ == "__main__":
    main()
