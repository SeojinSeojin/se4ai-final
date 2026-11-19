"""Explain which customers to contact first using similar campaign records."""

from heapq import nsmallest
from random import Random

import ezr
from demo_marketing_01_remember import FEATURES
from demo_marketing_02_guess import CAMPAIGN_FEATURES, NEIGHBORS, fit, guess
from demo_marketing_04_flow import TARGETS, score


def outcomes(response, *estimates):
    return (
        f"{response:.0%} responded. They averaged {sum(estimates[:-1]):.1f} purchases "
        f"and {estimates[-1]:,.0f} days as customers"
    )


def shopping_profile(row, columns):
    return ", ".join(
        f"{label} {row[at]:,.0f}" if row[at] != "?" else f"{label} unknown"
        for label, at in columns
    )


def main():
    source = ezr.csv("data/Marketing_Analytics.csv")
    names = next(source)
    records = list(enumerate(source, start=1))
    Random(42).shuffle(records)
    candidates, history = records[:100], records[100:]
    model = fit(names, (row for _, row in history), CAMPAIGN_FEATURES, TARGETS)
    record_numbers = {id(row): number for row, (number, _) in zip(model.rows, history)}
    profiles = fit(names, (row for _, row in candidates), CAMPAIGN_FEATURES, ()).rows
    _, *channels, tenure = [col.at for col in model.y]
    baseline = ezr.o(
        purchases=ezr.adds(
            sum(row[at] for at in channels)
            for row in model.rows if all(row[at] != "?" for at in channels)
        ),
        tenure=model.cols[tenure],
    )

    ranked = []
    for (number, _), profile in zip(candidates, profiles):
        priority = score(model, profile, baseline)
        if priority is not None:
            ranked.append((priority, number, profile))
    ranked.sort(key=lambda entry: (-entry[0], entry[1]))
    budget = 10
    selected, skipped = ranked[:budget], ranked[budget:]
    columns = [(label, model.names.index(name)) for name, label in FEATURES.items()]

    print(f"Contact priorities for Sam | {budget} contacts available for {len(candidates)} customers")
    print(f"Each estimate uses the {NEIGHBORS} most similar customers in a separate set of past records, "
          "matched on household details, shopping history and earlier campaign replies.")
    print("Campaign response counts for half of the ranking. Purchase counts and recorded time "
          "as a customer each count for a quarter. Longer recorded tenure is a proxy for loyalty.")
    print("Record 1 is the first customer after the CSV header.")

    print("\nWho should I skip, and why? Two examples just outside the budget")
    cutoff, _, last_selected = selected[-1]
    cutoff_estimates = guess(model, last_selected)
    print(f"  Among customers similar to the last person who made the list, "
          f"{outcomes(*cutoff_estimates)}.")
    for priority, number, profile in skipped[:2]:
        estimates = guess(model, profile)
        print(f"  Skip record {number:,} this round. Among similar customers, "
              f"{outcomes(*estimates)}.")
        if priority == cutoff:
            print("    This customer tied at the budget cutoff. The lower record number got the spot.")
        elif estimates[0] < cutoff_estimates[0] and sum(estimates[1:-1]) < sum(cutoff_estimates[1:-1]):
            print("    Similar customers responded less often and made fewer purchases than those "
                  "for the last person who made the list.")
        else:
            print("    Together, those results put this customer below the last available spot.")

    print("\nWho should I contact first, and how did similar customers respond?")
    response_at = model.y[0].at
    response_labels = {1: "Responded", 0: "No recorded response", "?": "Unknown"}
    for _, number, profile in selected[:2]:
        print(f"  Contact record {number:,} ({shopping_profile(profile, columns)}).")
        print(f"    Among similar customers, {outcomes(*guess(model, profile))}.")
        closest = nsmallest(3, model.rows, key=lambda row: ezr.xdist(model, profile, row))
        for row in closest:
            print(f"    Record {record_numbers[id(row)]:,} — {response_labels[row[response_at]]} "
                  f"({shopping_profile(row, columns)})")
    print("\nThese are past campaign results. Use them to prioritize the contact list.")


if __name__ == "__main__":
    main()
