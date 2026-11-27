"""Rank outreach candidates with a small, shared budget for response lookups."""
from random import Random

from demo_marketing_01_remember import RESPONSE, TENURE, customers, purchases
from demo_marketing_02_guess import PAST_CAMPAIGNS, guess

FEATURES = ("RECENCY", TENURE, "purchases") + PAST_CAMPAIGNS
SEED_PER_GROUP = 16
FOLLOWUP_PER_LIST = 8
SHORTLIST = 10


def family(row):
    return any((row[column] or 0) > 0 for column in ("KIDHOME", "TEENHOME"))


def rank(pool, history):
    scored = [
        (guess(row, history, FEATURES, RESPONSE)[0], line)
        for line, row in pool.items()
    ]
    return sorted(scored, key=lambda item: (-item[0], item[1]))


def main():
    pool, archived = {}, {}
    seen = set()
    for line, record in customers():
        profile = {name: value for name, value in record.items() if name != RESPONSE}
        key = tuple(profile.items())
        if key in seen:
            continue
        seen.add(key)
        pool[line] = dict(profile, purchases=purchases(profile))
        archived[line] = record

    eligible_count = len(pool)
    history = []
    lookups = 0

    def look_up(lines):
        nonlocal lookups
        for line in lines:
            row = pool.pop(line)
            response = archived[line][RESPONSE]
            lookups += 1
            if response in (0, 1):
                history.append(dict(row, **{RESPONSE: response}))

    rng = Random(42)
    for has_kids in (False, True):
        group = [line for line, row in pool.items() if family(row) == has_kids]
        look_up(rng.sample(group, min(SEED_PER_GROUP, len(group))))

    if history:
        # Re-rank after the first batch so its outcomes can inform family lookups.
        for candidates in (lambda row: True, family):
            ranking = rank({line: row for line, row in pool.items() if candidates(row)},
                           history)
            look_up(line for _, line in ranking[:FOLLOWUP_PER_LIST])

    print("Mail and phone priorities for Sam")
    print(f"In this replay, scoring used {lookups:,} of {eligible_count:,} archived responses "
          f"({lookups / max(eligible_count, 1):.1%} of distinct records).")
    print("We started with a random sample from households with and without known kids,")
    print("then checked more of the leading prospects for each campaign.")
    print("Both lists share those lookups. Only customers whose response was left hidden are ranked.")
    print("CSV line numbers count the header as line 1. Matching customer records count once.")

    if not history:
        print("No usable past responses were found for either campaign.")
        return

    ranking = rank(pool, history)
    lists = (
        ("1. First contacts for general outreach", ranking),
        ("2. First contacts for the family campaign (child or teen at home)",
         [(share, line) for share, line in ranking if family(pool[line])]),
    )
    print("The percentages show how many similar customers in the sample said yes before.")
    print("Similarity uses shopping frequency, time since last purchase, tenure and earlier offers.")
    for title, choices in lists:
        print(f"\n{title}")
        if not choices:
            print("No eligible customers left to rank.")
        for share, line in choices[:SHORTLIST]:
            print(f"  CSV line {line:>4}  |  {share:>3.0%} of similar customers responded")


if __name__ == "__main__":
    main()
