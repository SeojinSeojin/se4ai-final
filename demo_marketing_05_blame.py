"""Explain patterns in recorded campaign response and frequent web visits."""

from statistics import mean, quantiles

from demo_marketing_01_remember import CHANNELS, RESPONSE, customers, purchases, summarize
from demo_marketing_02_guess import PAST_CAMPAIGNS
from demo_marketing_03_certify import split

VISITS = "NUMWEBVISITSMONTH+"


def show_medians(groups, measures):
    for label, measure in measures:
        first, second = (summarize(group, measure, ",.0f") for group in groups)
        print(f"  {label}: {first} vs {second}")


def previous_response(row):
    answers = [row[column] for column in PAST_CAMPAIGNS]
    if 1 in answers:
        return 1
    return None if None in answers else 0


def main():
    rows = [row for _, row in customers()]
    ignored, responded = split(
        [row for row in rows if row[RESPONSE] in (0, 1)], RESPONSE, lambda value: value == 0
    )

    print("1. What do customers who ignored the last campaign have in common?")
    print(f"{len(ignored):,} customers did not respond and {len(responded):,} responded.")
    print("Nonresponders tended to shop less often, had gone longer since their last")
    print("purchase and were less likely to have accepted an earlier campaign.")
    print("Typical values (median for nonresponders vs responders):")
    show_medians((ignored, responded), (
        ("Days since last purchase", lambda row: row["RECENCY"]),
        ("Purchases across web, store and catalog", purchases),
        ("Monthly website visits", lambda row: row[VISITS]),
    ))
    first, second = (summarize(group, previous_response, ".0%", mean)
                     for group in (ignored, responded))
    print(f"  Accepted at least one of five earlier campaigns: {first} vs {second}")

    print("\n2. Why do some people visit the website a lot but hardly ever buy?")
    complete = [row for row in rows if row[VISITS] is not None and purchases(row) is not None]
    visit_cutoff = quantiles(
        [row[VISITS] for row in complete], n=4, method="inclusive"
    )[2]
    purchase_cutoff = quantiles(
        [purchases(row) for row in complete], n=4, method="inclusive"
    )[0]
    frequent, _ = split(complete, VISITS, lambda count: count >= visit_cutoff)
    light = [row for row in frequent if purchases(row) <= purchase_cutoff]
    others = [row for row in frequent if purchases(row) > purchase_cutoff]
    print(f"Among {len(frequent):,} customers with {visit_cutoff:g}+ monthly visits,")
    print(f"{len(light):,} ({len(light) / len(frequent):.0%}) recorded {purchase_cutoff:g} or fewer purchases.")
    print("These cutoffs come from the upper quarter for visits and lower quarter for purchases.")
    print("Typical values (median for light buyers vs other frequent visitors):")
    show_medians((light, others), (
        ("Monthly website visits", lambda row: row[VISITS]),
        ("Web purchases", lambda row: row[CHANNELS[1]]),
        ("Store purchases", lambda row: row[CHANNELS[0]]),
        ("Catalog purchases", lambda row: row[CHANNELS[2]]),
        ("Household income", lambda row: row["INCOME"]),
    ))
    print("Light buyers shop less across all three channels and have lower recorded incomes.")
    print("Price sensitivity is one possibility. The file contains no reasons for visits,")
    print("and monthly visits and historical purchases cover different or unspecified periods.")
    print("Visit counts alone give little reason to prioritize these customers for paid outreach.")


if __name__ == "__main__":
    main()
