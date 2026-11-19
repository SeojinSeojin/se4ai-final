"""Choose campaign prospects with a limited budget for historical response lookups."""

from pathlib import Path
from random import seed

import ezr
from demo_marketing_02_guess import CAMPAIGNS, PROFILE, fit
from demo_marketing_05_blame import CAMPAIGN_PROFILE


LOOKUP_BUDGET = 50
SHORTLIST_SIZE = 10
RESPONSE = "RESPONSE+"
INPUTS = (*PROFILE, *CAMPAIGNS, *CAMPAIGN_PROFILE.values())


def shortlist(title, candidates, results):
    print(f"\n{title}")
    ranked = sorted((-yes / total, -total, number, yes)
                    for number, row in candidates for yes, total in [results(row)])
    for rate, support, number, yes in ranked[:SHORTLIST_SIZE]:
        print(f"  Customer row {number:>4,} — {-rate:.0%} ({yes} of {-support} sampled)")
    if not ranked:
        print("  No eligible customers remain in this group.")


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    names = next(source)
    customers = list(source)
    response_at = names.index(RESPONSE)
    header = [*names, "RowX"]
    masked = []
    for number, row in enumerate(customers, start=1):
        profile = [*row, number]
        profile[response_at] = "?"
        masked.append(profile)
    pool = fit(header, masked, (*INPUTS, "RowX"), (RESPONSE,))
    # fit places the ignored row number immediately before the sole target.
    looked_up = set()

    def lookup(row):
        number = row[-2]
        looked_up.add(number)
        return [*row[:-1], customers[number - 1][response_at]]

    seed(42)
    history = ezr.clone(pool, ezr.acquire(pool, cap=LOOKUP_BUDGET, label=lookup))
    tree = ezr.tree(history, history.rows)
    counts = {id(group): (sum(row[-1] == 1 for row in group.rows), len(group.rows))
              for group in ezr.leafs(tree)}

    def results(row):
        return counts[id(ezr.leaf(tree, row))]

    candidates = [(row[-2], row) for row in pool.rows if row[-2] not in looked_up]
    kid_at = pool.names.index("KIDHOME")
    families = [(number, row) for number, row in candidates
                if row[kid_at] != "?" and row[kid_at] > 0]

    print(f"We looked up the last campaign result for {len(looked_up):,} of "
          f"{len(customers):,} customers and used those same results for both lists.")
    print("We started with a few random lookups, then looked up customers whose profiles")
    print("resembled our best results more than the rest. All listed customers were scored")
    print("without using their own last campaign result.")
    print("Percentages are past response rates among the sampled customers in the same")
    print("model group. Treat them as ranking signals for a similar offer.")
    print("Ties favor groups with more examples, then lower row numbers.")
    print("Customer row numbers start at 1 after the header.")

    shortlist("Who should get the first calls or mailings?", candidates, results)
    print("\nFamily eligibility requires at least one child recorded in KIDHOME.")
    shortlist("Who should we contact for the family campaign?",
              families, results)


if __name__ == "__main__":
    main()
