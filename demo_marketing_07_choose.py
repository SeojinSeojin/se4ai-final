"""Choose outreach candidates using a small sample of past responses."""

from random import Random

from demo_marketing_01_remember import RESPONSE, purchases, read_customers
from demo_marketing_02_guess import PAST_CAMPAIGNS, nearest_customers
from demo_marketing_05_blame import young_children


LOOKUP_BUDGET = 64
CONTACT_BUDGET = 10
MATCH_COUNT = 15
FEATURES = ("Purchases", "RECENCY", "Earlier offers accepted", "KIDHOME", "TEENHOME")


def shortlist(ranked, title):
    print(f"\n{title}")
    if not ranked:
        print("No eligible customers could be ranked.")
    for accepted, total, line in ranked[:CONTACT_BUDGET]:
        print(f"  CSV line {line:,} — {accepted} of {total} similar customers accepted.")


def main():
    customers = read_customers()
    profiles = []
    families = set()
    for line, row in customers:
        offers = [row[name] for name in PAST_CAMPAIGNS]
        profile = dict(zip(FEATURES, (
            purchases(row),
            row["RECENCY"],
            sum(offers) if all(value in (0, 1) for value in offers) else None,
            row["KIDHOME"],
            row["TEENHOME"],
        )))
        profiles.append((line, profile))
        if young_children(row) or (row["TEENHOME"] or 0) > 0:
            families.add(line)

    sample = Random(42).sample(customers, min(LOOKUP_BUDGET, len(customers)))
    profiles_by_line = dict(profiles)
    history = []
    for line, row in sample:
        response = row[RESPONSE]
        if response in (0, 1):
            history.append((line, {**profiles_by_line[line], RESPONSE: response}))

    print(f"Looked up {len(sample):,} of {len(customers):,} past campaign results "
          f"and found {len(history):,} recorded answers.")
    print(f"Assumed up to {CONTACT_BUDGET} mail or phone contacts per campaign.")
    print("We compare customers by purchase count, how recently they bought, earlier "
          "offers accepted, and the number of children and teens at home.")
    print(f"We rank by the share who accepted among up to {MATCH_COUNT} similar "
          "customers, excluding each customer's own result. Ties go by CSV line.")
    print("These are estimates from the latest recorded offer. The family campaign "
          "could get a different response.")

    ranked = []
    for line, profile in profiles:
        if all(profile[name] is None for name in FEATURES):
            continue
        matches = nearest_customers(
            profile, [customer for customer in history if customer[0] != line],
            FEATURES, (RESPONSE,),
        )[:MATCH_COUNT]
        if matches:
            ranked.append((sum(row[RESPONSE] == 1 for _, row in matches), len(matches), line))
    ranked.sort(key=lambda result: (-result[0] / result[1], result[2]))

    family_ranked = [result for result in ranked if result[2] in families]
    shortlist(ranked, "1. Who to contact for the general campaign")
    shortlist(
        family_ranked,
        "2. Who to contact for the family campaign (children or teens at home)",
    )
    if ranked and ranked[:CONTACT_BUDGET] == family_ranked[:CONTACT_BUDGET]:
        print("Everyone on the general shortlist also has children or teens at home.")


if __name__ == "__main__":
    main()
