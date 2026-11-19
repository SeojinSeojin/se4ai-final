"""Explain a limited-budget campaign using similar historical customers."""

from heapq import nsmallest
from pathlib import Path
from random import Random
from statistics import mean

import ezr


# Use shopping patterns and earlier campaigns for matching. Keep the outcomes
# being predicted out of the match, along with costs and demographic fields.
PROFILE = {
    "RECENCY": "days since last purchase",
    "MNTWINES": "wine spending",
    "MNTREGULARPRODS": "regular-product spending",
    "ACCEPTEDCMPOVERALL": "earlier offers accepted",
}
NEIGHBOR_COUNT = 30
DISPLAY_COUNT = 5
CONTACT_SHARE = 0.20

# Weights apply to the average goal score within each group.
GOALS = {
    "offer response": (0.50, ("RESPONSE+",)),
    "shopping activity": (
        0.30,
        (
            "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
            "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+",
        ),
    ),
    "length of customer relationship": (0.15, ("CUSTOMER_DAYS+",)),
    "complaint record": (0.05, ("COMPLAIN-",)),
}


REASONS = {
    "offer response": "more people like them responded to the offer",
    "shopping activity": "people like them made more purchases or web visits overall",
    "length of customer relationship": "people like them had been customers longer",
    "complaint record": "fewer people like them had complained",
}


def goal_scores(table, neighbors):
    columns = {col.txt: col for col in table.y}
    scores = {}
    for label, (_, names) in GOALS.items():
        levels = []
        for name in names:
            col = columns[name]
            values = [row[col.at] for _, row in neighbors if row[col.at] != "?"]
            if values:
                # Binary outcomes are already on a 0–1 scale.
                level = (
                    mean(values) if name in {"RESPONSE+", "COMPLAIN-"}
                    else mean(ezr.norm(col, value) for value in values)
                )
                levels.append(1 - abs(col.goal - level))
        scores[label] = mean(levels) if levels else 0.5
    return scores


def profile(row):
    return ", ".join(
        f"{label} {value if value != '?' else 'unknown'}"
        for label, value in zip(PROFILE.values(), row)
    )


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    header = next(source)
    goal_names = [name for _, names in GOALS.values() for name in names]
    fields = [*PROFILE, *goal_names]
    positions = [header.index(name) for name in fields]
    customers = [
        (record, [row[at] for at in positions])
        for record, row in enumerate(source, start=1)
    ]
    Random(42).shuffle(customers)
    candidates, history = customers[:60], customers[60:]
    table = ezr.Tbl([fields, *(row for _, row in history)])
    response_at = fields.index("RESPONSE+")

    ranked = []
    for record, row in candidates:
        neighbors = nsmallest(
            NEIGHBOR_COUNT, history, key=lambda example: ezr.xdist(table, row, example[1])
        )
        scores = goal_scores(table, neighbors)
        priority = sum(GOALS[label][0] * score for label, score in scores.items())
        ranked.append((priority, record, row, neighbors, scores))

    ranked.sort(key=lambda entry: (-entry[0], entry[1]))
    slots = max(1, int(len(ranked) * CONTACT_SHARE))
    threshold = ranked[slots - 1]

    print(f"Sam, use the {slots} contact slots for the highest-ranked of "
          f"{len(candidates)} example customers.")
    print("I assumed a 20% contact budget. Past offer response carries the most weight, "
          "followed by shopping activity, time as a customer, and few complaints.")
    print("Time as a customer is a sign of an established relationship. "
          "The file does not tell us who will stay.")
    print("Record numbers count data rows from 1. The example customers' own "
          "responses and other outcomes were held out when ranking them.")

    print("\nWho to skip this round, and why")
    for entry in ranked[slots:]:
        _, record, row, neighbors, scores = entry
        differences = {
            label: GOALS[label][0] * (threshold[4][label] - score)
            for label, score in scores.items()
        }
        reason = max(differences, key=differences.get)
        if differences[reason] > 0:
            explanation = (
                f"Record {threshold[1]} took the last slot. The main reason was that "
                f"{REASONS[reason]}, compared with the matches for record {record}."
            )
        else:
            explanation = "They tied at the cutoff, so the lower record number got the slot."
        print(f"  Skip record {record} this round ({profile(row)}).")
        print(f"    {explanation}")
        print(f"    {response_summary(neighbors, response_at)}")

    print("\nWho to contact, and how similar customers responded")
    print("  Contact these records in priority order: "
          + ", ".join(str(entry[1]) for entry in ranked[:slots]))
    for _, record, row, neighbors, _ in ranked[:slots]:
        print(f"\n  Contact record {record} ({profile(row)}).")
        print(f"    {response_summary(neighbors, response_at)} Five closest matches:")
        for match, past_row in neighbors[:DISPLAY_COUNT]:
            response = {1: "responded", 0: "did not respond"}.get(
                past_row[response_at], "response unknown"
            )
            print(f"    Record {match} {response} ({profile(past_row)}).")


def response_summary(neighbors, response_at):
    outcomes = [row[response_at] for _, row in neighbors]
    known = outcomes.count(0) + outcomes.count(1)
    return (
        f"{outcomes.count(1)} of {known} similar customers with a known response "
        "responded to the offer."
    )


if __name__ == "__main__":
    main()
