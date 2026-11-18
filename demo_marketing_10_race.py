"""Compare three ways to spend the same outreach budget on a past campaign."""

from random import Random
from statistics import mean

from demo_marketing_01_remember import RESPONSE, TENURE, percentiles, purchases, read_customers
from demo_marketing_02_guess import PAST_CAMPAIGNS, nearest_customers
from demo_marketing_07_choose import CONTACT_BUDGET, FEATURES, LOOKUP_BUDGET, MATCH_COUNT
from demo_marketing_09_spot import INCOME, SPEND


def profile(row):
    offers = [row[name] for name in PAST_CAMPAIGNS]
    return dict(zip(FEATURES, (
        purchases(row), row["RECENCY"],
        sum(offers) if all(value in (0, 1) for value in offers) else None,
        row["KIDHOME"], row["TEENHOME"],
    )))


def main():
    customers = read_customers()
    sample = Random(42).sample(customers, min(LOOKUP_BUDGET, len(customers)))
    sampled_lines = {line for line, _ in sample}
    history = [
        (line, {**profile(row), RESPONSE: row[RESPONSE]})
        for line, row in sample if row[RESPONSE] in (0, 1)
    ]
    candidates = []
    for line, row in customers:
        if line in sampled_lines or row[RESPONSE] not in (0, 1):
            continue
        inputs = profile(row)
        if all(value is not None for value in (*inputs.values(), row[INCOME], row[SPEND])):
            candidates.append((line, row, inputs))

    budget = min(CONTACT_BUDGET, len(candidates))
    if not history or not budget:
        print("There are too few recorded campaign results to compare the three lists.")
        return

    earlier_offers = FEATURES[2]
    spend_rank = percentiles([row[SPEND] for _, row, _ in candidates])
    offer_rank = percentiles([inputs[earlier_offers] for _, _, inputs in candidates])

    def response_score(candidate):
        matches = nearest_customers(candidate[2], history, FEATURES, (RESPONSE,))
        return mean(row[RESPONSE] for _, row in matches[:MATCH_COUNT])

    methods = (
        ("Similar customers", response_score),
        ("Highest income", lambda candidate: candidate[1][INCOME]),
        ("Highest spending and most earlier yeses", lambda candidate:
         spend_rank[candidate[1][SPEND]] + offer_rank[candidate[2][earlier_offers]]),
    )
    print(f"Each method gets {budget} contacts from the same {len(candidates):,} customers.")
    print(f"The similar-customer method learns from {len(history)} separate records "
          f"and ranks by the share who said yes among up to {MATCH_COUNT} matches.")
    print("Matches use purchase count, time since last purchase, earlier offers accepted, "
          "and children and teens at home.")
    print("The current rule gives equal weight to spending rank and earlier acceptance rank. "
          "Ties go by CSV line.")

    responses = []
    for label, score in methods:
        picked = sorted(candidates, key=lambda candidate: (-score(candidate), candidate[0]))[:budget]
        yes = sum(row[RESPONSE] == 1 for _, row, _ in picked)
        responses.append(yes)
        tenure = [row[TENURE] for _, row, _ in picked if row[TENURE] is not None]
        tenure_summary = f"{mean(tenure):,.0f} days" if tenure else "unknown"
        print(f"\n{label} — {yes} of {budget} said yes on the recorded offer, "
              f"{mean(inputs[FEATURES[0]] for _, _, inputs in picked):.1f} past purchases "
              f"on average, average time as a customer {tenure_summary}.")

    for question, baseline in zip(
        ("Does this beat contacting the richest customers?",
         "Does this find more responders than the current rule?"),
        responses[1:],
    ):
        gap = responses[0] - baseline
        result = (f"Yes, it found {gap} more." if gap > 0 else
                  f"No, it found {-gap} fewer." if gap < 0 else
                  "They tied.")
        print(f"\n{question} {result}")

    print("\nThis test uses one past offer. Purchases and time as a customer describe "
          "past behavior. Future sales and retention remain unknown.")


if __name__ == "__main__":
    main()
