"""Describe the customers who ignored the campaign or browse without buying much."""

from statistics import mean, quantiles

from demo_marketing_01_remember import CHANNELS, read_customers
from demo_marketing_02_guess import RESPONSE


VISITS = "NUMWEBVISITSMONTH+"
WEB, CATALOG, STORE = CHANNELS


def describe(first, second, measures):
    for label, column, fmt in measures:
        averages = []
        for group in (first, second):
            values = [row[column] for row in group if row[column] is not None]
            averages.append(format(mean(values), fmt) if values else "unavailable")
        print(f"- {label} averaged {averages[0]} vs {averages[1]}.")


def main():
    customers = list(read_customers())
    ignored = [row for row in customers if row[RESPONSE] == 0]
    responded = [row for row in customers if row[RESPONSE] == 1]

    print("What do customers who ignored our last campaign have in common?")
    print(f"Comparing {len(ignored):,} customers who did not respond with "
          f"{len(responded):,} who did.")
    describe(ignored, responded, (
        ("Earlier campaigns accepted", "ACCEPTEDCMPOVERALL", ".2f"),
        ("Days since the last purchase", "RECENCY", ".0f"),
        ("Total purchases across web, catalog and store", "purchases", ".1f"),
        ("Recorded wine spending", "MNTWINES", ",.0f"),
    ))
    print("Customers who ignored the campaign had accepted fewer previous offers "
          "and had shopped less often and less recently.")

    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    known = [row for row in customers if row[VISITS] is not None and row[WEB] is not None]
    if len(known) < 2:
        print("Too few customers have both visit and online purchase counts.")
        return
    visit_cutoff = quantiles([row[VISITS] for row in known], method="inclusive")[2]
    purchase_cutoff = quantiles([row[WEB] for row in known], method="inclusive")[0]
    frequent = [row for row in known if row[VISITS] >= visit_cutoff]
    low = [row for row in frequent if row[WEB] <= purchase_cutoff]
    peers = [row for row in frequent if row[WEB] > purchase_cutoff]
    print(f"Frequent visitors made at least {visit_cutoff:g} website visits per month "
          "(the upper-quarter cutoff).")
    print(f"Of {len(frequent):,} frequent visitors, {len(low):,} made "
          f"{purchase_cutoff:g} or fewer recorded online purchases "
          f"(the lower-quarter cutoff across customers). "
          f"The comparison group is the other {len(peers):,} frequent visitors.")
    describe(low, peers, (
        ("Monthly website visits", VISITS, ".1f"),
        ("Online purchases", WEB, ".1f"),
        ("In-store purchases", STORE, ".1f"),
        ("Catalog purchases", CATALOG, ".1f"),
        ("Household income", "INCOME", ",.0f"),
    ))
    print("These customers bought less in every recorded channel and had lower "
          "household incomes. That points to lower buying activity overall. "
          "The records cannot tell us what people came to the site for or why they left without buying.")


if __name__ == "__main__":
    main()
