"""Rank outreach candidates with a limited sample of past campaign outcomes."""

from random import Random

from demo_marketing_01_remember import RESPONSE, read_customers
from demo_marketing_02_guess import CAMPAIGN_FIELDS, NEIGHBORS, estimate_from

LOOKUP_BUDGET = 150
SHORTLIST_SIZE = 10


def show_shortlist(title, candidates):
    print(f"\n{title} ({len(candidates):,} eligible)")
    print(f"{'CSV row':>8}  {'Similar customers who said yes':>30}")
    for chance, row, _ in candidates[:SHORTLIST_SIZE]:
        print(f"{row:>8}  {chance:>30.0%}")


def main():
    customers = list(read_customers())
    Random(42).shuffle(customers)
    sample = customers[:LOOKUP_BUDGET]
    candidates = customers[LOOKUP_BUDGET:]
    training = [(row, customer) for row, customer in sample
                if customer[RESPONSE] is not None]

    print(f"Used {len(training):,} known responses from {len(sample):,} randomly selected "
          f"customer records out of {len(customers):,}.")
    if not training:
        print("The sample has no known responses, so neither campaign can be ranked.")
        return

    predict = estimate_from(training, CAMPAIGN_FIELDS, (RESPONSE,))
    ranked = []
    for row, customer in candidates:
        profile = {field: customer[field] for field in CAMPAIGN_FIELDS}
        chance, = predict(profile)
        has_kids = any((profile[field] or 0) > 0 for field in ("KIDHOME", "TEENHOME"))
        ranked.append((chance, row, has_kids))
    ranked.sort(key=lambda item: (-item[0], item[1]))

    print(f"Each score is the share who said yes among up to {NEIGHBORS} similar sampled "
          "customers, based on household details, shopping and earlier campaigns.")
    print(f"Start with up to {SHORTLIST_SIZE} contacts per campaign. CSV row 1 is the header.")
    print("The response field is used only for the sampled records, which are left off the lists.")
    show_shortlist("General campaign", ranked)
    show_shortlist("Family campaign (at least one child or teen at home)",
                   [item for item in ranked if item[2]])
    print("\nThese scores describe past campaign response. Future response and retention are unverified.")


if __name__ == "__main__":
    main()
