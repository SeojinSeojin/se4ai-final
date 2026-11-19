"""Choose campaign contacts with a small budget for past response lookups."""

import random
from pathlib import Path

import ezr
from demo_marketing_02_guess import CAMPAIGN, fit, predict
from demo_marketing_04_flow import RESPONSE


LOOKUP_BUDGET = 50
SHORTLIST_SIZE = 10


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    records = ezr.csv(str(path))
    names = next(records)
    response = names.index(RESPONSE)
    kids = names.index("KIDHOME")
    history = list(records)

    # Keep responses out of the table until ezr requests a lookup.
    candidates = [row.copy() for row in history]
    record_numbers = {id(row): number for number, row in enumerate(candidates, 1)}
    for row in candidates:
        row[response] = "?"

    looked_up = {}

    def lookup(row):
        number = record_numbers[id(row)]
        outcome = looked_up[number] = history[number - 1][response]
        labeled = row.copy()
        # Acquisition requires a numeric goal. Unknown outcomes are omitted from training.
        labeled[response] = 0.5 if outcome == "?" else outcome
        return labeled

    source = ezr.Tbl([names])
    pool = fit(source, candidates, CAMPAIGN, {RESPONSE})
    random.seed(42)
    labeled = ezr.acquire(pool, cap=LOOKUP_BUDGET, label=lookup)
    training = [row for row in labeled if row[response] in (0, 1)]

    print(f"Checked {len(looked_up):,} past responses for {len(candidates):,} "
          f"customers ({len(looked_up) / len(candidates):.1%} of the file).")
    print(f"{len(training):,} lookups had a recorded answer. We started with a random")
    print("sample, then checked more customers whose profiles resembled past responders.")
    if not training:
        print("There are no recorded answers to rank either campaign's contacts.")
        return

    model = fit(source, training, CAMPAIGN, {RESPONSE})
    peer_count = min(30, len(training))  # predict compares up to 30 neighbors.
    ranked = []
    for number, row in enumerate(candidates, 1):
        if number not in looked_up:
            share = predict(model, row)[RESPONSE]
            ranked.append((round(share * peer_count), number, row))
    ranked.sort(key=lambda entry: (-entry[0], entry[1]))

    print("We rank customers whose own answers were left unchecked using the number")
    print("of similar customers with a recorded yes. Similarity uses shopping history,")
    print("earlier offers and customer details. These counts guide a trial outreach.")
    print("Record numbers start at 1 after the CSV header and break ties.")

    def show(title, entries):
        print(f"\n{title}")
        if not entries:
            print("  No eligible customers.")
        for yes, number, _ in entries[:SHORTLIST_SIZE]:
            print(f"  Record {number:>4} — {yes} of {peer_count} similar "
                  "customers responded.")

    show("Who should get the first mail or phone contacts?", ranked)
    print("\nThe family campaign uses the file’s count of children at home (KIDHOME).")
    show("Who should get the first family campaign contacts?",
         [entry for entry in ranked if entry[2][kids] != "?" and entry[2][kids] > 0])


if __name__ == "__main__":
    main()
