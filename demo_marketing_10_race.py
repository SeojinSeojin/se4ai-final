"""Compare three contact lists against held-out campaign responses."""

from random import Random
from statistics import mean

import ezr
from demo_marketing_01_remember import purchases
from demo_marketing_02_guess import CHANNELS, DATA, PROFILE, nearest
from demo_marketing_04_flow import RESPONSE
from demo_marketing_09_spot import TOTAL


CONTACTS = 100
PAST_YES = "ACCEPTEDCMPOVERALL"
INCOME = PROFILE[0]
SHOPPING = tuple(name for _, name in CHANNELS)
INPUTS = (*PROFILE, "RECENCY", *SHOPPING, PAST_YES)


def main():
    source = ezr.csv(DATA)
    names = next(source)
    records = [dict(zip(names, row)) for row in source]
    eligible = [
        row for row in records
        if row[RESPONSE] in (0, 1) and all(row[name] != "?" for name in (INCOME, TOTAL, PAST_YES))
    ]
    Random(42).shuffle(eligible)
    split = len(eligible) // 4
    test, history = eligible[:split], eligible[split:]
    budget = min(CONTACTS, len(test))
    if not budget or not history:
        print("There are too few complete campaign records to compare contact lists.")
        return

    def features(row):
        return [row[name] for name in INPUTS]

    peers = ezr.Tbl([
        [*(name.rstrip("+-") for name in INPUTS), RESPONSE],
        *([*features(row), row[RESPONSE]] for row in history),
    ])
    spending_rule = ezr.Tbl([
        [TOTAL + "+", PAST_YES + "+"],
        *([row[TOTAL], row[PAST_YES]] for row in history),
    ])

    def advice(row):
        neighbors = nearest(peers, features(row)) or peers.rows
        return mean(peer[-1] for peer in neighbors)

    rules = (
        ("Customer-matching advice", advice),
        ("Highest income", lambda row: row[INCOME]),
        ("High spending and most past yeses",
         lambda row: -ezr.ydist(spending_rule, [row[TOTAL], row[PAST_YES]])),
    )
    print(f"Campaign replay with the same budget of {budget} contacts per list")
    print(f"We built the advice from {len(history):,} customers and ranked the same "
          f"{len(test):,} other customers before checking their campaign responses.")
    print(f"{len(records) - len(eligible):,} records lacked a usable response or a field "
          "required by the comparison rules.")
    print("The advice ranks customers by how often similar customers said yes, using "
          "profile, shopping activity and earlier offers.")
    print("We give total spending and the number of earlier yeses equal weight after "
          "putting them on the same scale. Ties use the shuffled order for every list.")

    responses = []
    for label, score in rules:
        selected = sorted(test, key=score, reverse=True)[:budget]
        yes = sum(row[RESPONSE] for row in selected)
        responses.append(yes)
        counts = [purchases(*(row[name] for name in SHOPPING)) for row in selected]
        averages = []
        for values, unit in ((counts, "past purchases"),
                             ([row["CUSTOMER_DAYS+"] for row in selected], "days as a customer")):
            known = [value for value in values if value != "?"]
            if known:
                averages.append(f"{mean(known):,.1f} {unit} on average")
        print(f"  {label}  |  {yes} of {budget} said yes ({yes / budget:.1%})"
              + "".join(f"  |  {average}" for average in averages))

    print()
    for question, baseline in zip(
        ("1. Did the advice beat contacting the richest customers?",
         "2. Did it beat targeting high spenders who said yes to past offers?"),
        responses[1:],
    ):
        difference = responses[0] - baseline
        if difference:
            verdict = "Yes" if difference > 0 else "No"
            direction = "more" if difference > 0 else "fewer"
            answer = f"{verdict}. The advice found {abs(difference)} {direction} responders."
        else:
            answer = "They tied on responders."
        print(f"{question} {answer}")

    print("\nThis replay assumes shopping history and earlier offers were known before "
          "the campaign. Purchase counts and time as a customer describe past behavior. "
          "A new campaign test would show how targeting affects future buying and retention.")


if __name__ == "__main__":
    main()
