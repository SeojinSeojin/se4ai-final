"""Compare three ways of spending the same outreach budget."""

from bisect import bisect_left, bisect_right
from random import Random
from statistics import mean

from demo_marketing_01_remember import RESPONSE, TENURE, read_customers
from demo_marketing_02_guess import CAMPAIGN_FIELDS, estimate_from
from demo_marketing_09_spot import SPEND


PAST_CAMPAIGNS = "ACCEPTEDCMPOVERALL"


def percentile(values, value):
    """Give customers with the same value the same rank."""
    return (bisect_left(values, value) + bisect_right(values, value)) / (2 * len(values))


def main():
    customers = list(read_customers())
    Random(42).shuffle(customers)
    split = len(customers) * 7 // 10
    history = customers[:split]
    required = ("INCOME", SPEND, PAST_CAMPAIGNS, RESPONSE, "purchases", TENURE)
    candidates = [(row, c) for row, c in customers[split:]
                  if all(c[field] is not None for field in required)]
    budget = max(1, len(candidates) // 5)
    predict = estimate_from(history, CAMPAIGN_FIELDS, (RESPONSE,))
    spending = sorted(c[SPEND] for _, c in candidates)
    acceptances = sorted(c[PAST_CAMPAIGNS] for _, c in candidates)

    strategies = (
        ("Similar customers", lambda c: predict(c)[0]),
        ("Highest income", lambda c: c["INCOME"]),
        ("Most spent and most past yeses",
         lambda c: percentile(spending, c[SPEND]) + percentile(acceptances, c[PAST_CAMPAIGNS])),
    )

    print(f"We set aside 30% of customers for a historical check. Each method could "
          f"contact {budget} of the same {len(candidates)} customers with complete comparison data.")
    print("The advice ranks customers by how often similar customers in the other 70% said yes.")
    print("We reveal the set-aside customers' answers only to count how each list did.")
    print("The current rule gives equal weight to a customer's spending rank and past yes rank.")
    print()
    print(f"{'Contact list':<32} {'Said yes':>14} {'Avg. past spend':>16} "
          f"{'Avg. past buys':>15} {'Avg. years as customer':>23}")
    counts = []
    for label, score in strategies:
        selected = sorted(candidates, key=lambda item: (-score(item[1]), item[0]))[:budget]
        group = [c for _, c in selected]
        yes = sum(c[RESPONSE] == 1 for c in group)
        counts.append(yes)
        print(f"{label:<32} {yes:>5} ({yes / budget:>6.1%}) "
              f"{mean(c[SPEND] for c in group):>16,.0f} "
              f"{mean(c['purchases'] for c in group):>15.1f} "
              f"{mean(c[TENURE] for c in group) / 365.25:>23.1f}")

    for question, baseline in (
        ("Is the advice better than calling our richest customers for campaign response?", counts[1]),
        ("Does it find more responders than our current rule?", counts[2]),
    ):
        difference = counts[0] - baseline
        result = (f"Yes. It found {difference} more people who said yes." if difference > 0
                  else f"No. It found {-difference} fewer people who said yes." if difference < 0
                  else "They tied on the number of people who said yes.")
        print(f"\n{question}\n{result}")

    print("\nIf the goal is more yeses, the response counts show which list to favor.")
    print("Use the past shopping and tenure columns to see what each list prioritizes.")
    print("This historical comparison leaves future purchases, retention and the effect of contacting customers unknown.")


if __name__ == "__main__":
    main()
