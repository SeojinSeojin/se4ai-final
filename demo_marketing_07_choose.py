"""Rank campaign prospects using a small sample of past responses."""

from random import Random

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import CAMPAIGN, RESPONSE, make_predictor


LOOKUP_BUDGET = 100
SHORTLIST_SIZE = 10


def kids_at_home(customer):
    return any((customer[key] or 0) > 0 for key in ("KIDHOME", "TEENHOME"))


def print_shortlist(question, ranked):
    print(f"\n{question}")
    print(f"{'Record':>6}  {'Similar customers who said yes':>30}")
    for estimate, record in ranked[:SHORTLIST_SIZE]:
        print(f"{record:>6}  {estimate:>29.0%}")


def main():
    customers = list(read_customers())
    Random(42).shuffle(customers)
    history = customers[:LOOKUP_BUDGET]
    prospects = customers[LOOKUP_BUDGET:]
    for customer in prospects:
        del customer[RESPONSE]

    known = [customer for customer in history if customer[RESPONSE] is not None]
    if not known:
        print("The sampled records have no past responses, so neither list can be ranked.")
        return

    predict = make_predictor(known, CAMPAIGN, RESPONSE)
    ranked = sorted(
        ((predict(customer), customer["record"], kids_at_home(customer))
         for customer in prospects),
        key=lambda result: (-result[0], result[1]),
    )

    print(f"Checked the past campaign result for {len(history):,} of "
          f"{len(customers):,} records ({len(history) / len(customers):.1%}). "
          f"{len(known):,} had a result on file.")
    print(f"Ranked the other {len(prospects):,} customers by how often similar "
          "customers in the sample said yes.")
    print("The ranking uses household details and earlier offer history.")
    print("Record is the data row number, counting from 1 below the header.")

    print_shortlist("Who should we contact first?",
                    [(estimate, record) for estimate, record, _ in ranked])
    print_shortlist("Who should we contact for the family campaign?",
                    [(estimate, record) for estimate, record, family in ranked if family])
    print("The family list includes households with at least one child or teen at home. "
          "It uses response to the past campaign as a guide.")


if __name__ == "__main__":
    main()
