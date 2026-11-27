"""Explain paid outreach decisions with outcomes from similar customers."""

from random import Random
from statistics import mean

from demo_marketing_01_remember import percentile, read_customers
from demo_marketing_02_guess import CAMPAIGN, similar_customers
from demo_marketing_04_flow import TARGETS


def main():
    customers = list(read_customers())
    Random(42).shuffle(customers)
    split = len(customers) // 5
    candidates = customers[:split]
    history = [
        row for row in customers[split:]
        if row["RESPONSE"] in (0, 1)
        and all(row[name] is not None for name in TARGETS[1:])
    ]
    purchase_counts, tenure_days = (
        sorted(row[name] for row in history) for name in TARGETS[1:]
    )

    ranked = []
    for customer, peers in zip(candidates, similar_customers(history, candidates, CAMPAIGN, 25)):
        response, purchases, tenure = (mean(row[name] for row in peers) for name in TARGETS)
        score = mean((response, percentile(purchases, purchase_counts),
                      percentile(tenure, tenure_days)))
        ranked.append((score, customer["record"], peers, response, purchases, tenure))
    ranked.sort(reverse=True)
    budget = max(1, len(ranked) // 10)

    print("Who should Sam spend the mail and phone budget on?")
    print(f"Assumed budget: {budget} of {len(candidates)} customers in a separate sample.")
    print("We match by household, age, income, marital status, education and earlier")
    print("offers accepted. We give equal weight to the share who accepted the recorded")
    print("campaign, purchase rank and time-on-file rank. Time on file is a rough proxy")
    print("for staying. Ranks compare with the separate history group.")
    print("Record numbers count data rows from 1, excluding the header.")

    print("\nContact these customers first (showing the top two).")
    for _, record, peers, response, purchases, tenure in ranked[:2]:
        print(f"  Record {record}: {round(response * len(peers))} of {len(peers)} similar customers")
        print(f"    accepted the recorded campaign. They averaged {purchases:.1f} purchases")
        print(f"    and {tenure:,.0f} days on file.")
        print("    Five closest matches and whether they accepted the campaign:")
        for peer in peers[:5]:
            answer = "Yes" if peer["RESPONSE"] == 1 else "No"
            print(f"      Record {peer['record']}: {answer}")

    _, _, _, min_response, min_purchases, min_tenure = ranked[budget - 1]
    print("\nSave the budget on these customers (showing the two lowest ranked).")
    print("  At the budget cutoff, similar customers accepted at "
          f"{min_response:.0%}, averaged")
    print(f"  {min_purchases:.1f} purchases and had {min_tenure:,.0f} days on file.")
    for _, record, _, response, purchases, tenure in reversed(ranked[-2:]):
        reasons = [
            message for lower, message in (
                (response < min_response, f"fewer accepted the offer ({response:.0%})"),
                (purchases < min_purchases, f"they bought less often ({purchases:.1f} purchases on average)"),
                (tenure < min_tenure, f"they had less time on file ({tenure:,.0f} days on average)"),
            ) if lower
        ]
        print(f"  Record {record}: ranked below the contacts the budget covers.")
        if reasons:
            print("    Among similar customers, " + ", and ".join(reasons) + ".")


if __name__ == "__main__":
    main()
