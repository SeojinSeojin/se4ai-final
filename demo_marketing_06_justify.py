"""Explain a limited-budget outreach shortlist with historical examples."""

from random import Random
from statistics import median

from demo_marketing_01_remember import purchase_count, read_customers
from demo_marketing_02_guess import OUTREACH, RESPONSE, nearest_customers
from demo_marketing_04_flow import PANEL_SIZE, TENURE, observed_outcomes


CONTACT_LIMIT = 3


def shopping_history(row):
    summary = f"{purchase_count(row):g} purchases, {row[TENURE]:g} days as a customer"
    if row["RECENCY"] is not None:
        summary += f", days since last purchase {row['RECENCY']:g}"
    return summary


def main():
    unique = {}
    for line, row in read_customers():
        unique.setdefault(tuple(row.items()), (line, row))
    records = list(unique.values())
    Random(42).shuffle(records)
    candidates = list(observed_outcomes(records[:PANEL_SIZE]))
    history = list(observed_outcomes(records[PANEL_SIZE:]))
    if len(candidates) <= CONTACT_LIMIT or not history:
        print("There are too few customer records to demonstrate both outreach decisions.")
        return

    line_numbers = {id(row): line for line, row in records}
    purchases = median(map(purchase_count, history))
    tenure = median(row[TENURE] for row in history)

    def assess(row):
        matches = nearest_customers(history, row, OUTREACH, RESPONSE)
        responders = [match for match in matches if match[RESPONSE] == 1]
        buyers = [match for match in responders if purchase_count(match) >= purchases]
        established = sum(match[TENURE] >= tenure for match in buyers)
        return (established / len(matches), line_numbers[id(row)], row, matches,
                len(responders), len(buyers), established)

    ranked = sorted(map(assess, candidates), key=lambda result: (-result[0], result[1]))
    print(f"Mail and phone priorities for a sample of {len(candidates)} customers")
    print(f"With room for {CONTACT_LIMIT} contacts in this example, give priority to customers "
          "whose closest matches most often replied, bought regularly, and had been customers longer.")
    print(f"That means a recorded reply, at least {purchases:g} purchases, and at least "
          f"{tenure:g} days as a customer. The purchase and tenure cutoffs are historical medians.")
    print("Time as a customer is the available stand-in for staying. Matches use household "
          "details, shopping habits, tenure, and earlier offer acceptances.")

    def explain(result):
        score, line, row, matches, replies, regular_buyers, established = result
        print(f"  CSV line {line} ({shopping_history(row)})")
        print(f"    Of {len(matches)} similar customers, {replies} replied. "
              f"Of those, {regular_buyers} made at least {purchases:g} purchases and "
              f"{established} also had at least {tenure:g} days as a customer "
              f"({score:.0%} of all matches).")

    print("\nContact these customers first")
    for result in ranked[:CONTACT_LIMIT]:
        explain(result)
        print("    Closest examples from that group")
        for match in result[3][:5]:
            reply = "yes" if match[RESPONSE] == 1 else "no"
            print(f"      CSV line {line_numbers[id(match)]} ({shopping_history(match)})"
                  f" — replied {reply}")

    cutoff = ranked[CONTACT_LIMIT - 1][0]
    print(f"\nSkip paid outreach for now (examples from the bottom of the list)")
    print(f"  The last available contact spot went to a customer with {cutoff:.0%} of matches "
          "meeting all three criteria. Ties go to the earlier CSV line.")
    for result in reversed(ranked[max(CONTACT_LIMIT, len(ranked) - CONTACT_LIMIT):]):
        explain(result)
        print("    Other customers are a better use of the limited mail and phone budget.")


if __name__ == "__main__":
    main()
