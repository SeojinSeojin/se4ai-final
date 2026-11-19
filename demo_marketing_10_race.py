"""Compare three ways to spend the same customer contact budget."""

from random import Random
from statistics import mean

import ezr
from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import CALL, RESPONSE, forecasts
from demo_marketing_04_flow import TENURE
from demo_marketing_09_spot import SPEND


EARLIER = "ACCEPTEDCMPOVERALL"
FEATURES = (*CALL, SPEND, "MNTWINES")
OUTCOMES = (*CHANNELS, TENURE, RESPONSE)


def summarize(rows, actual):
    purchases, tenure, response = zip(*(actual(row) for row in rows))
    return sum(response), mean(purchases), mean(tenure)


def answer(advice, baseline, budget, *, show_shopping=False):
    yes, purchases, tenure = advice
    old_yes, old_purchases, old_tenure = baseline
    difference = yes - old_yes
    if difference:
        direction = "more" if difference > 0 else "fewer"
        print(f"  {'Yes' if difference > 0 else 'No'}. The advice found "
              f"{abs(difference)} {direction} responders ({yes} vs {old_yes}) "
              f"for the same {budget} contacts.")
    else:
        print(f"  Both lists found {yes} responders for {budget} contacts.")
    if show_shopping:
        print(f"  The advice list averaged {purchases:.1f} recorded purchases vs "
              f"{old_purchases:.1f}, and {tenure:,.0f} recorded customer days vs "
              f"{old_tenure:,.0f}.")


def main():
    source = ezr.Tbl(ezr.csv(str(DATA)))
    column = source.names.index
    income, spend, earlier = map(column, ("INCOME", SPEND, EARLIER))
    outcomes = [column(name) for name in OUTCOMES]

    def actual(row):
        *channels, tenure, response = (row[at] for at in outcomes)
        return sum(channels), tenure, response

    required = (income, spend, earlier, *outcomes)
    rows = [row for row in source.rows if all(row[at] != "?" for at in required)]
    Random(42).shuffle(rows)
    split = len(rows) // 5
    test, training = rows[:split], rows[split:]
    budget = max(1, len(test) // 10)

    history = ezr.clone(source, training)
    shopping = ezr.Tbl([["Purchases+", "Tenure+"],
                        *(actual(row)[:2] for row in training)])

    def advice_scores():
        for *channels, tenure, response in forecasts(source, training, test, FEATURES, OUTCOMES):
            yield -response, ezr.ydist(shopping, [sum(channels), tenure])

    def current_score(row):
        return sum(ezr.norm(history.cols[at], row[at]) for at in (spend, earlier))

    recommended = [row for row, _ in sorted(zip(test, advice_scores()),
                                            key=lambda pair: pair[1])[:budget]]
    richest = sorted(test, key=lambda row: row[income], reverse=True)[:budget]
    current = sorted(test, key=current_score, reverse=True)[:budget]
    advice, rich, usual = (summarize(group, actual)
                           for group in (recommended, richest, current))

    print(f"We tested three contact lists on the same {len(test):,} customers, "
          f"with a budget of {budget} contacts each (about 10%).")
    print(f"We used {len(training):,} separate customer records to build the advice. "
          "We checked the recorded campaign answers after picking the lists.")
    if len(rows) < len(source.rows):
        print(f"We left out {len(source.rows) - len(rows):,} records missing a "
              "baseline detail or a result needed for the comparison.")
    print("The advice starts with customers whose 25 closest matches said yes most often. "
          "Ties favor a combination of more purchases and longer tenure among those matches.")
    print("Matches use customer details, days since the last purchase, earlier offers accepted, "
          "and spending. The current rule gives equal weight to total spend and earlier offers "
          "accepted after putting them on the same scale.")

    print("\nIs the advice better than just contacting the richest customers?")
    answer(advice, rich, budget, show_shopping=True)
    print("\nDoes the advice find more responders than our spending and past-campaign rule?")
    answer(advice, usual, budget)
    print("\nThese results come from a past campaign. Recorded customer days measure tenure "
          "at the time of the data. Extra sales and future retention from a new mailing "
          "or call would need to be measured in a live test.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
