"""Describe customer traits associated with two recorded marketing outcomes."""

from statistics import NormalDist, median, pstdev, quantiles

from demo_marketing_01_remember import load_customers, purchases
from demo_marketing_02_guess import RESPONSE
from demo_marketing_03_certify import compare
from demo_marketing_04_flow import TENURE


VISITS = "NUMWEBVISITSMONTH+"
TRAITS = (
    ("Household income", lambda row: row["INCOME"], ",.0f"),
    ("Have children at home", lambda row: at_home(row["KIDHOME"]), ".0%"),
    ("Have teenagers at home", lambda row: at_home(row["TEENHOME"]), ".0%"),
    ("Days since last purchase", lambda row: row["RECENCY"], ".1f"),
    ("Days as a customer", lambda row: row[TENURE], ",.0f"),
    ("Age", lambda row: row["AGE"], ".1f"),
)


def at_home(count):
    return None if count is None else count > 0


def describe(groups, labels, traits):
    """Show up to four clear differences, ranked on a comparable scale."""
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(traits)))
    differences = []
    for label, measure, fmt in traits:
        pairs = [(member, measure(row)) for member, row in groups]
        result = compare(pairs, critical)
        if result is None:
            continue
        first, second, n_first, n_second, low, high = result
        if low > 0 or high < 0:
            spread = pstdev(value for _, value in pairs if value is not None)
            differences.append((
                abs(first - second) / spread,
                f"  {label}: {first:{fmt}} for {labels[0]} ({n_first:,}) "
                f"vs. {second:{fmt}} for {labels[1]} ({n_second:,}).",
            ))
    if differences:
        for _, line in sorted(differences, reverse=True)[:4]:
            print(line)
    else:
        print("  The available records show no clear differences on the traits checked.")


def main():
    customers = [row for _, row in load_customers()]

    print("What do customers who ignored the last campaign have in common?")
    responses = [(row[RESPONSE] == 0, row) for row in customers if row[RESPONSE] in (0, 1)]
    ignored = sum(member for member, _ in responses)
    print(f"{ignored:,} of {len(responses):,} customers with a known outcome did not respond.")
    print("The biggest clear differences in averages or shares were:")
    describe(responses, ("nonresponders", "responders"), TRAITS + (
        ("Recorded purchases across all channels", purchases, ".1f"),
        ("Website visits per month", lambda row: row[VISITS], ".1f"),
        ("Accepted at least one earlier campaign",
         lambda row: at_home(row["ACCEPTEDCMPOVERALL"]), ".0%"),
    ))

    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    shopping = [(row, purchases(row)) for row in customers if row[VISITS] is not None]
    shopping = [(row, orders) for row, orders in shopping if orders is not None]
    if len(shopping) < 2:
        print("There are too few complete visit and purchase records to compare.")
        return
    frequent = quantiles([row[VISITS] for row, _ in shopping], method="inclusive")[2]
    low_orders = quantiles([orders for _, orders in shopping], method="inclusive")[0]
    shoppers = [(orders <= low_orders, row) for row, orders in shopping if row[VISITS] >= frequent]
    low = sum(member for member, _ in shoppers)
    print(f"Among {len(shoppers):,} customers with at least {frequent:g} monthly visits, "
          f"{low:,} ({low / len(shoppers):.0%}) had at most {low_orders:g} recorded purchases "
          "across web, catalog, and store.")
    print("These cutoffs come from the top quarter of visits and bottom quarter of purchases "
          "in the full comparison pool, including ties.")
    print("Compared with frequent visitors who bought more, the clearest differences were:")
    describe(shoppers, ("low-purchase visitors", "other frequent visitors"), TRAITS)
    print("These records describe who buys less. They cannot tell us why someone visited "
          "or what stopped them from buying.")


if __name__ == "__main__":
    main()
