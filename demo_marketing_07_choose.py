"""Choose outreach customers using a small sample of past campaign replies."""

from random import Random

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import OUTREACH, RESPONSE, estimate
from demo_marketing_05_blame import child_at_home
from demo_marketing_06_justify import CONTACT_LIMIT


LOOKUP_LIMIT = 64


def main():
    records = {}
    for line, row in read_customers():
        profile = tuple((name, value) for name, value in row.items() if name != RESPONSE)
        records.setdefault(profile, (line, row))

    candidates = list(records.values())
    Random(42).shuffle(candidates)
    sample_size = min(LOOKUP_LIMIT, len(candidates) // 3)
    sampled, candidates = candidates[:sample_size], candidates[sample_size:]
    history = [row for _, row in sampled if row[RESPONSE] is not None]

    print(f"Checked {len(sampled)} past campaign replies out of {len(records)} distinct "
          f"customer records. {len(history)} checks found a recorded reply or nonreply.")
    print(f"Assuming room for {CONTACT_LIMIT} contacts per campaign. CSV line numbers "
          "count the header as line 1. Ties go to the earlier line.")

    ranked = []
    for line, row in candidates:
        # Give the estimator only information available before this campaign.
        profile = {name: row[name] for name in OUTREACH}
        rate = estimate(history, profile, OUTREACH, RESPONSE)
        if rate is not None:
            ranked.append((rate, line, row))
    ranked.sort(key=lambda result: (-result[0], result[1]))

    families = [result for result in ranked
                if child_at_home(result[2]) or (result[2]["TEENHOME"] or 0) > 0]

    for title, shortlist in (
        ("General campaign — customers most likely to respond", ranked),
        ("Family campaign — customers with a child or teen at home", families),
    ):
        print(f"\n{title}")
        if not shortlist:
            print("  No eligible customers could be ranked with the available replies.")
        for rate, line, _ in shortlist[:CONTACT_LIMIT]:
            print(f"  CSV line {line} — {rate:.0%} of similar sampled customers replied.")

    if ranked:
        print("\nUse these percentages to prioritize contacts. They come from a small "
              "sample of past replies, and the new offer may perform differently.")


if __name__ == "__main__":
    main()
