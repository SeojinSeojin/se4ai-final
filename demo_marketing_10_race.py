"""Compare three ways to spend the same campaign contact budget."""

import csv
from random import Random
from statistics import mean

from demo_marketing_01_remember import DATA, number
from demo_marketing_02_guess import CALL_FIELDS, RESPONSE, similar_customers
from demo_marketing_04_flow import TENURE, purchases
from demo_marketing_07_choose import LOOKUP_BUDGET
from demo_marketing_09_spot import INCOME, TOTAL


PAST_ACCEPTANCES = "ACCEPTEDCMPOVERALL"


def compare(shortlist, baseline, label):
    difference = sum(row[RESPONSE] for row in shortlist) - sum(
        row[RESPONSE] for row in baseline
    )
    if difference:
        direction = "more" if difference > 0 else "fewer"
        print(f"The recommendation found {abs(difference)} {direction} responders than "
              f"{label} with the same number of contacts.")
    else:
        print(f"The recommendation tied {label} on responders.")


def main():
    fields = (*CALL_FIELDS, TOTAL, PAST_ACCEPTANCES, RESPONSE)
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [{field: number(row, field) for field in fields}
                     for row in csv.DictReader(source)]

    Random(42).shuffle(customers)
    history = customers[:LOOKUP_BUDGET]
    candidates = [row for row in customers[LOOKUP_BUDGET:]
                  if all(row[field] is not None for field in fields)]
    budget = max(1, len(candidates) // 10)

    def response_score(customer):
        peers = similar_customers(customer, history, CALL_FIELDS, (RESPONSE,))
        return mean(peer[RESPONSE] for peer in peers)

    # Give spending and past acceptances equal weight on a common 0 to 1 scale.
    spend_scale = max(row[TOTAL] for row in candidates) or 1
    acceptance_scale = max(row[PAST_ACCEPTANCES] for row in candidates) or 1

    def current_score(customer):
        return customer[TOTAL] / spend_scale + customer[PAST_ACCEPTANCES] / acceptance_scale

    recommended = sorted(candidates, key=response_score, reverse=True)[:budget]
    richest = sorted(candidates, key=lambda row: row[INCOME], reverse=True)[:budget]
    current = sorted(candidates, key=current_score, reverse=True)[:budget]

    print(f"Past-campaign replay with {budget:,} contacts per list "
          f"from {len(candidates):,} shoppers with complete records.")
    print(f"The recommendation ranks shoppers by how often similar shoppers responded "
          f"in a separate sample of {len(history)} records.")
    print("The current rule gives equal weight to spending and past acceptances, "
          "each measured as a share of the largest value in the candidate pool.\n")
    print(f"{'Contact list':<27} {'Responders':>16} {'Avg. past buys':>15} {'Avg. tenure':>14}")
    for label, shortlist in (("Similar-shopper advice", recommended),
                             ("Highest income", richest),
                             ("Spending + past yeses", current)):
        count = sum(row[RESPONSE] for row in shortlist)
        rate = count / len(shortlist)
        tenure = mean(row[TENURE] for row in shortlist)
        print(f"{label:<27} {count:>5,} ({rate:>6.1%}) "
              f"{mean(map(purchases, shortlist)):>15.1f} {tenure:>9,.0f} days")

    print("\nIs the advice better than calling the richest shoppers?")
    compare(recommended, richest, "the highest-income list")
    print("\nDoes the advice find more responders than the current rule?")
    compare(recommended, current, "the spending and past-acceptance list")
    print("\nPast purchases and time as a customer describe who each list reaches. "
          "This replay measures recorded offer responses. Future purchases and retention "
          "would need to be measured in a new campaign.")


if __name__ == "__main__":
    main()
