"""Compare three contact lists against a held-out campaign."""

from bisect import bisect_left, bisect_right
from random import Random
from statistics import mean

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import CAMPAIGN, RESPONSE, make_predictor


SPEND = "MNTTOTAL"
PAST_YES = "ACCEPTEDCMPOVERALL"
TENURE = "CUSTOMER_DAYS+"


def current_rule(training):
    reference = {
        key: sorted(row[key] for row in training if row[key] is not None)
        for key in (SPEND, PAST_YES)
    }

    def score(customer):
        ranks = []
        for key, values in reference.items():
            value = customer[key]
            if value is not None and values:
                ranks.append((bisect_left(values, value) + bisect_right(values, value))
                             / (2 * len(values)))
        return sum(ranks)

    return score


def average(customers, key, fmt):
    values = [row[key] for row in customers if row[key] is not None]
    return format(mean(values), fmt) if values else "unavailable"


def compare(question, modeled, baseline, baseline_name, budget):
    difference = modeled - baseline
    answer = "Yes" if difference > 0 else "No"
    detail = (f"{abs(difference):,} {'more' if difference > 0 else 'fewer'}"
              if difference else "the same number of")
    print(f"\n{question}")
    print(f"{answer}. In this historical check, the suggested list found {detail} "
          f"responders ({modeled:,} vs {baseline:,} for {baseline_name} "
          f"out of {budget:,} contacts each).")


def main():
    customers = list(read_customers())
    Random(42).shuffle(customers)
    split = len(customers) // 5
    training = customers[split:]
    test = [row for row in customers[:split] if row[RESPONSE] is not None]
    if not test or not any(row[RESPONSE] is not None for row in training):
        print("There are too few recorded campaign answers to compare the lists.")
        return

    budget = max(1, len(test) // 10)
    predict = make_predictor(training, CAMPAIGN, RESPONSE)
    rules = {
        "Suggested list": predict,
        "Highest income": lambda row: row["INCOME"] if row["INCOME"] is not None else -float("inf"),
        "Spending and past yeses": current_rule(training),
    }
    print(f"Historical campaign check on {len(test):,} separate records with known answers.")
    print(f"Assumed budget: {budget:,} contacts per list, about 10% of those records.")
    print("The suggested list uses the answers of similar customers in the training group.")
    print("The current rule gives equal weight to spending rank and earlier campaign yes rank.")
    print()
    print(f"{'Contact list':<25} {'Said yes':>8} {'Yes rate':>9} "
          f"{'Avg past spend':>15} {'Avg days with us':>17}")
    responses = {}
    for name, score in rules.items():
        selected = sorted(test, key=lambda row: (-score(row), row["record"]))[:budget]
        yes = sum(row[RESPONSE] == 1 for row in selected)
        responses[name] = yes
        print(f"{name:<25} {yes:>8,} {yes / budget:>9.1%} "
              f"{average(selected, SPEND, ',.0f'):>15} "
              f"{average(selected, TENURE, ',.0f'):>17}")

    compare("Is this better than contacting our richest customers?",
            responses["Suggested list"], responses["Highest income"], "highest income", budget)
    compare("Does this find more responders than using spending and past yeses?",
            responses["Suggested list"], responses["Spending and past yeses"],
            "the current rule", budget)
    print("\nPast spending and time as a customer describe each list's history. "
          "The file has no follow-up on future purchases or retention.")
    print("The results measure who said yes in the recorded campaign. "
          "The added effect of a mailer or phone call remains unknown.")


if __name__ == "__main__":
    main()
