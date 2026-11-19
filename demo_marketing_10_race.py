"""Compare three outreach lists on the same held-out campaign records."""

from bisect import bisect_right
from random import Random
from statistics import mean

import ezr
from demo_marketing_01_remember import DATA
from demo_marketing_04_flow import OUTCOMES, coupon
from demo_marketing_06_justify import summarize


CONTACTS = 100
BASELINE_FIELDS = ("INCOME", "MNTTOTAL", "ACCEPTEDCMPOVERALL")


def main():
    names, *rows = ezr.csv(str(DATA))
    targets = [names.index(name) for name in OUTCOMES]
    income, spend, past_yes = (names.index(name) for name in BASELINE_FIELDS)
    response = targets[0]

    # Keep identical profiles together even if their response labels differ.
    profiles = {}
    for row in rows:
        profile = tuple(row[:response] + row[response + 1:])
        profiles.setdefault(profile, {})[row[response]] = row
    records = [next(iter(group.values())) for group in profiles.values() if len(group) == 1]
    records = [row for row in records if row[response] in (0, 1)
               and all(row[at] != "?" for at in (*targets, income, spend, past_yes))]
    Random(42).shuffle(records)
    split = len(records) // 2
    history, holdout = records[:split], records[split:]
    budget = min(CONTACTS, len(holdout))
    benchmarks = summarize(*(mean(row[at] for row in history) for at in targets))
    spend_history, yes_history = (sorted(row[at] for row in history) for at in (spend, past_yes))

    def advice(row):
        return coupon(names, history, row, benchmarks)

    def incumbent(row):
        # Both ranks have the same scale and contribute equally.
        return bisect_right(spend_history, row[spend]) + bisect_right(yes_history, row[past_yes])

    strategies = (
        ("Our advice", advice),
        ("Highest income", lambda row: row[income]),
        ("High spend + past yeses", incumbent),
    )
    results = []
    print(f"Campaign replay with {budget} contacts per list from {len(holdout):,} held-out records.")
    print("Duplicate profiles count once. The replay uses records with known comparison")
    print("fields and outcomes, and skips profiles with conflicting responses.")
    print(f"Advice uses {len(history):,} other records. It puts customers first when similar")
    print("households meet all three historical averages for response, purchases and tenure.")
    print("Within each group, it prioritizes expected response, then purchases and tenure.")
    print("The current rule gives equal weight to spending rank and past campaign acceptance rank.")
    print("\nContact list               Said yes     Avg. purchases     Avg. customer days")
    for label, score in strategies:
        selected = sorted(holdout, key=score, reverse=True)[:budget]
        yes, purchases, days = summarize(*(mean(row[at] for row in selected) for at in targets))
        responders = sum(row[response] for row in selected)
        results.append(responders)
        print(f"{label:25} {responders:3}/{budget} ({yes:5.1%}) {purchases:14.1f} {days:21,.0f}")

    for question, baseline in zip(
        ("Is our advice better than contacting the richest customers?",
         "Does our advice find more responders than your current rule?"),
        results[1:],
    ):
        difference = results[0] - baseline
        print(f"\n{question}")
        if difference:
            direction = "more" if difference > 0 else "fewer"
            answer = "Yes" if difference > 0 else "No"
            print(f"  {answer} on campaign response. Our list found {abs(difference)} {direction} "
                  f"responders for the same {budget} contacts.")
        else:
            print(f"  The two lists tied at {baseline} responders for {budget} contacts each.")
    print("\nPurchases and customer days describe past shopping and tenure. This replay")
    print("measures how well each list finds recorded responders. A live test would")
    print("measure the effect of outreach on new purchases, responses and retention.")


if __name__ == "__main__":
    main()
