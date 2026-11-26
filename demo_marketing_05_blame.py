"""Describe the customers who skipped the campaign or browse without buying much."""

from statistics import NormalDist, quantiles

from demo_marketing_01_remember import RECENCY, RESPONSE, TENURE, read_customers
from demo_marketing_03_certify import compare, split


VISITS = "NUMWEBVISITSMONTH+"
PROFILE = {
    "INCOME": "Household income",
    "KIDHOME": "Children at home",
    "TEENHOME": "Teenagers at home",
    "AGE": "Age in years",
    TENURE: "Days as a customer",
}


def print_differences(groups, fields):
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(fields)))
    found = False
    for field, label in fields.items():
        result = compare(groups, field, critical)
        if result is None:
            continue
        first, second, low, high, _ = result
        if low > 0 or high < 0:
            print(f"  {label} averaged {first:,.2f} vs {second:,.2f}.")
            found = True
    if not found:
        print("  The measures checked gave no clear differences between the groups.")


def main():
    rows = [row for _, row in read_customers()]
    responders, ignored = split(rows, RESPONSE, 1)

    print("What do customers who ignored our last campaign have in common?")
    print(f"{len(ignored):,} of {len(ignored) + len(responders):,} customers with a recorded "
          "result did not respond.")
    print(f"Average habits and traits of nonresponders vs {len(responders):,} responders")
    print_differences((ignored, responders), {
        RECENCY: "Days since the last purchase",
        "ACCEPTEDCMPOVERALL": "Earlier campaign offers accepted",
        "purchases": "Web, catalog and store purchases combined",
        **PROFILE,
    })

    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    visit_counts = [row[VISITS] for row in rows if row[VISITS] is not None]
    purchase_counts = [row["purchases"] for row in rows if row["purchases"] is not None]
    if min(len(visit_counts), len(purchase_counts)) < 2:
        print("There are too few visit or purchase records to compare.")
        return

    visit_cutoff = quantiles(visit_counts, n=4, method="inclusive")[-1]
    purchase_cutoff = quantiles(purchase_counts, n=4, method="inclusive")[0]
    frequent, _ = split(rows, VISITS, visit_cutoff)
    low_buyers = [row for row in frequent
                  if row["purchases"] is not None and row["purchases"] <= purchase_cutoff]
    other_buyers = [row for row in frequent
                    if row["purchases"] is not None and row["purchases"] > purchase_cutoff]

    print(f"Frequent visitors had at least {visit_cutoff:g} web visits per month "
          "(the top-quarter cutoff, including ties).")
    print(f"Of {len(low_buyers) + len(other_buyers):,} frequent visitors with purchase counts, "
          f"{len(low_buyers):,} made {purchase_cutoff:g} or fewer purchases across web, "
          "catalog and store (the bottom-quarter cutoff, including ties).")
    print("Average habits and traits of low buyers vs frequent visitors who bought more")
    print_differences((low_buyers, other_buyers), PROFILE)
    print("These customer records show who tends to browse and buy less. Finding out why "
          "would take evidence about what happened during their visits.")
    print("\nThe comparisons show clear differences after allowing for multiple checks. "
          "Each average uses customers with a recorded value for that measure.")


if __name__ == "__main__":
    main()
