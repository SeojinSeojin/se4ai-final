"""Build two contact lists with a limited number of past-response lookups."""

from random import seed

import ezr
from demo_marketing_02_guess import CAMPAIGN_FEATURES, RESPONSE, fit, guess


RESPONSE_BUDGET = 50
CONTACT_BUDGET = 10


def show_list(title, ranked):
    print(f"\n{title}")
    for rank, (rate, number, _) in enumerate(ranked[:CONTACT_BUDGET], start=1):
        print(f"  {rank:2}. CSV record {number:,} | {rate:.0%} of similar customers responded")


def main():
    source = ezr.csv("data/Marketing_Analytics.csv")
    names = next(source)
    rows = list(source)
    response_at = names.index(RESPONSE)
    profiles = fit(names, rows, CAMPAIGN_FEATURES, ())
    pool = ezr.Tbl([[*profiles.names, RESPONSE],
                    *([*profile, "?"] for profile in profiles.rows)])
    record_numbers = {id(row): number for number, row in enumerate(pool.rows, start=1)}
    looked_up = set()

    def lookup(profile):
        number = record_numbers[id(profile)]
        looked_up.add(number)
        return [*profile[:-1], rows[number - 1][response_at]]

    seed(42)
    history = ezr.clone(pool, ezr.acquire(pool, cap=RESPONSE_BUDGET, label=lookup))
    ranked = []
    for number, profile in enumerate(pool.rows, start=1):
        if number not in looked_up:
            rate, = guess(history, profile)
            if rate is not None:
                ranked.append((rate, number, profile))
    ranked.sort(key=lambda entry: (-entry[0], entry[1]))

    child_columns = [pool.names.index(name) for name in ("KIDHOME", "TEENHOME")]
    families = [entry for entry in ranked
                if any(entry[2][at] != "?" and entry[2][at] > 0 for at in child_columns)]

    print(f"Looked up {len(looked_up):,} past responses across {len(rows):,} customer records.")
    print(f"Ranked {len(ranked):,} other customers using the replies of similar shoppers.")
    print(f"Each list assumes room for {CONTACT_BUDGET} contacts. Use the list for your campaign.")
    print("CSV record 1 is the first customer after the header.")
    show_list("General campaign | Who to contact first", ranked)
    show_list(f"Family campaign | Who to contact first among {len(families):,} "
              "households with children or teens at home", families)
    print("\nThe percentages describe past replies among similar shoppers. "
          "The new family offer may get a different response.")


if __name__ == "__main__":
    main()
