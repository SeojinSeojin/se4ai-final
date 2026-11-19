"""Compare outreach rules at the same contact budget on held-out customers."""

from pathlib import Path
from random import Random
from statistics import mean

import ezr
from demo_marketing_02_guess import CAMPAIGN, SIGNUP, fit, predict
from demo_marketing_04_flow import PURCHASES, RESPONSE, TENURE


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    columns = {name: source.names.index(name) for name in
               (*PURCHASES, RESPONSE, TENURE, "INCOME", "MNTTOTAL", "ACCEPTEDCMPOVERALL")}

    def value(row, name):
        return row[columns[name]]

    def outcomes(row):
        return [sum(value(row, name) for name in PURCHASES),
                value(row, RESPONSE), value(row, TENURE)]

    rows = source.rows.copy()
    Random(42).shuffle(rows)
    split = len(rows) * 3 // 4
    history = [row for row in rows[:split] if value(row, RESPONSE) in (0, 1)]
    # Each rule ranks the same candidates with complete scoring and comparison data.
    candidates = [row for row in rows[split:]
                  if all(value(row, name) != "?" for name in columns)]
    budget = len(candidates) // 5

    signup = fit(source, history, SIGNUP, {*PURCHASES, RESPONSE, TENURE})
    goals = ezr.Tbl([["Purchases+", RESPONSE, TENURE],
                    *(outcomes(row) for row in history
                      if all(value(row, name) != "?" for name in (*PURCHASES, TENURE)))])

    def shopper_score(row):
        estimates = predict(signup, row)
        return -ezr.ydist(goals, [sum(estimates[name] for name in PURCHASES),
                                 estimates[RESPONSE], estimates[TENURE]])

    def top(score):
        return sorted(candidates, key=score, reverse=True)[:budget]

    def show(label, contacts):
        purchases, response, tenure = map(mean, zip(*(outcomes(row) for row in contacts)))
        yes = sum(value(row, RESPONSE) for row in contacts)
        print(f"{label} — {yes}/{budget} said yes ({response:.1%}), "
              f"{purchases:.1f} recorded purchases and {tenure:,.0f} days "
              "as a customer on average.")
        return purchases, response, tenure

    print(f"Same budget for every rule: {budget} contacts from {len(candidates)} "
          "customers set aside for testing.")
    print("The advice learns from a separate group. Each rule ranks the test")
    print("customers before we check who said yes in the recorded campaign.")

    print("\n1. Is the advice better than contacting the richest customers?")
    print("The advice gives equal weight to predicted purchases, response and time")
    print("as a customer, using peers with similar age, income and household details.")
    show("Highest income", top(lambda row: value(row, "INCOME")))
    show("Shopping, response and tenure advice", top(shopper_score))
    print("The results are mixed. The highest-income group had more recorded purchases")
    print("and more yeses. The group picked by the advice had longer recorded tenure.")

    print("\n2. Does the advice find more responders than past spending and yeses?")
    print("The comparison rule ranks by recorded spending and earlier yeses,")
    print("giving each rank equal weight. The advice ranks by how often 30 similar")
    print("customers said yes, using shopping history, past offers and customer details.")
    rank_totals = [0] * len(candidates)
    for name in ("MNTTOTAL", "ACCEPTEDCMPOVERALL"):
        values = sorted(value(row, name) for row in candidates)
        # Equal values receive equal ranks.
        ranks = {amount: rank for rank, amount in enumerate(values)}
        for index, row in enumerate(candidates):
            rank_totals[index] += ranks[value(row, name)]
    baseline = sorted(zip(rank_totals, candidates), key=lambda item: item[0], reverse=True)
    current = show("Past spending and yeses", [row for _, row in baseline[:budget]])
    campaign = fit(source, history, CAMPAIGN | {"MNTTOTAL"}, {RESPONSE})
    recommended = show("Response advice", top(lambda row: predict(campaign, row)[RESPONSE]))
    difference = round(budget * (recommended[1] - current[1]))
    if difference:
        print(f"{'Yes' if difference > 0 else 'No'}. The advice found "
              f"{abs(difference)} {'more' if difference > 0 else 'fewer'} responders.")
    else:
        print("Both rules found the same number of responders.")

    print("\nThese are historical results. Recorded customer tenure is a stand-in")
    print("for staying, and extra sales from contacting customers remain unmeasured.")


if __name__ == "__main__":
    main()
