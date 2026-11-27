"""Compare three ways to spend the same outreach budget."""

from random import Random
from statistics import mean

from demo_marketing_01_remember import percentile, read_customers
from demo_marketing_02_guess import CAMPAIGN, predict
from demo_marketing_04_flow import TARGETS


def shortlist(customers, scores, budget):
    ranked = sorted(zip(scores, customers),
                    key=lambda pair: (-pair[0], pair[1]["record"]))
    return [customer for _, customer in ranked[:budget]]


def summarize(label, customers):
    responders = sum(row["RESPONSE"] == 1 for row in customers)
    purchases, tenure = (mean(row[name] for row in customers) for name in TARGETS[1:])
    print(f"  {label} | {responders}/{len(customers)} said yes "
          f"({responders / len(customers):.1%}) | {purchases:.1f} purchases "
          f"| {tenure:,.0f} days on file (averages)")
    return responders


def comparison(difference):
    if difference == 0:
        return "the same number of responders"
    return f"{abs(difference)} {'more' if difference > 0 else 'fewer'} responders"


def main():
    customers = list(read_customers())
    Random(42).shuffle(customers)
    split = len(customers) // 5
    history = [row for row in customers[split:] if row["RESPONSE"] in (0, 1)
               and all(row[name] is not None for name in TARGETS[1:])]
    baseline_fields = ("MNTTOTAL", "ACCEPTEDCMPOVERALL")
    candidates = [
        row for row in customers[:split] if row["RESPONSE"] in (0, 1)
        and all(row[name] is not None
                for name in TARGETS[1:] + ("INCOME",) + baseline_fields)
    ]
    budget = max(1, len(candidates) // 10)

    purchase_ranks, tenure_ranks = (
        sorted(row[name] for row in history) for name in TARGETS[1:]
    )
    advice = (
        mean((response, percentile(purchases, purchase_ranks),
              percentile(tenure, tenure_ranks)))
        for response, purchases, tenure in predict(history, candidates, CAMPAIGN, TARGETS, 25)
    )
    richest = (row["INCOME"] for row in candidates)
    spending_ranks, acceptance_ranks = (
        sorted(row[name] for row in candidates) for name in baseline_fields
    )
    current = (
        mean((percentile(row["MNTTOTAL"], spending_ranks),
              percentile(row["ACCEPTEDCMPOVERALL"], acceptance_ranks)))
        for row in candidates
    )

    print(f"Same budget for each approach: {budget} of {len(candidates)} customers "
          "in a separate test group.")
    print("Our advice uses 25 similar customers from the other records and weighs")
    print("response, purchase rank and time-on-file rank equally. The current rule")
    print("weighs spending rank and earlier offers accepted rank equally. CSV row")
    print("order breaks ties.")
    print()
    advised = summarize("Our advice", shortlist(candidates, advice, budget))
    income = summarize("Richest customers first", shortlist(candidates, richest, budget))
    existing = summarize("Top spenders and past responders",
                         shortlist(candidates, current, budget))
    print()
    print("Is the advice better than calling the richest customers?")
    print(f"  For campaign response, it found {comparison(advised - income)}.")
    print("  The averages above show how the groups compare on recorded purchases and tenure.")
    print("Does the advice find more responders than the current rule?")
    print(f"  It found {comparison(advised - existing)} for the same number of contacts.")
    print()
    print("These results replay a recorded campaign. Time on file is a rough proxy")
    print("for staying, and a live test would measure additional sales from outreach.")


if __name__ == "__main__":
    main()
