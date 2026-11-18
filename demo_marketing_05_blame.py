"""Describe campaign nonresponse and frequent browsing with few online purchases."""

from demo_marketing_01_remember import CHANNELS, RESPONSE, purchases, read_customers
from demo_marketing_03_certify import compare, earlier_response


VISITS = "NUMWEBVISITSMONTH+"
WEB, CATALOG, STORE = CHANNELS


def field(name):
    return lambda row: row[name]


def young_children(row):
    count = row["KIDHOME"]
    return None if count is None else count > 0


def latest_nonresponse(row):
    response = row[RESPONSE]
    return None if response not in (0, 1) else response == 0


def print_browsing(rows):
    print("\n2. Why do some customers visit the website often and rarely buy online?")
    known = [row for row in rows if row[VISITS] is not None and row[WEB] is not None]
    if not known:
        print("No customers have both visit and online purchase counts.")
        return

    visits = sorted(row[VISITS] for row in known)
    orders = sorted(row[WEB] for row in known)
    frequent_cutoff = visits[3 * (len(known) - 1) // 4]
    low_order_cutoff = orders[(len(known) - 1) // 4]
    frequent = [row for row in known if row[VISITS] >= frequent_cutoff]
    print(f"Among customers with {frequent_cutoff:g} or more website visits per month,")
    print(f"compare those with {low_order_cutoff:g} or fewer recorded web purchases")
    print("with frequent visitors who bought online more often. Cutoffs come from")
    print("the upper quarter of visit counts and lower quarter of online purchase counts,")
    print("including customers tied at either cutoff.")
    differences = compare(frequent, lambda row: row[WEB] <= low_order_cutoff, [
        ("Store purchases", field(STORE), 1),
        ("Catalog purchases", field(CATALOG), 1),
        ("Purchases across all channels", purchases, 1),
        ("Households with young children", young_children, 100),
        ("Recorded income", field("INCOME"), 1),
    ])
    if differences == [-1, -1, -1, 1, -1]:
        print("These frequent visitors bought less in stores and by catalog too.")
        print("They also had lower recorded incomes and more often had young children.")
    print("The records show shopping patterns. To establish why people leave without")
    print("buying would take evidence such as checkout data or customer feedback.")
    print("Visits are monthly and the purchase window is unspecified, so a")
    print("per-visit conversion rate cannot be calculated from these counts.")


def main():
    rows = [row for _, row in read_customers()]
    print("1. What do customers who ignored the last campaign have in common?")
    print("We compare customers with no recorded acceptance to those who accepted.")
    print("Ranges show approximate 95% confidence across the comparisons in each")
    print("section. A range that includes zero leaves the direction uncertain.")
    differences = compare(rows, latest_nonresponse, [
        ("Customers who accepted at least one of five earlier offers", earlier_response, 100),
        ("Days since last purchase", field("RECENCY"), 1),
        ("Purchases across all channels", purchases, 1),
        ("Households with young children", young_children, 100),
    ])
    if differences == [-1, 1, -1, 1]:
        print("People who skipped the offer rarely accepted earlier ones, had gone")
        print("longer since their last purchase, and bought less often overall.")
        print("They were also more likely to have young children at home.")
    print_browsing(rows)


if __name__ == "__main__":
    main()
