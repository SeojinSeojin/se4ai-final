"""Compare three outreach rankings at the same contact budget."""

from random import Random

import ezr
from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import model
from demo_marketing_04_flow import RESPONSE
from demo_marketing_06_justify import PROFILE


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    at = {name: header.index(name) for name in header}
    recency, spend, offers, tenure = PROFILE
    rows = [row for row in source if row[at[RESPONSE]] in (0, 1)]
    Random(42).shuffle(rows)
    test_size = len(rows) // 4
    test, train = rows[:test_size], rows[test_size:]
    if not test or not train:
        print("There are too few recorded campaign replies to compare contact lists.")
        return

    # Tenure is a matching input. The campaign reply is the prediction target.
    features = (recency, spend, offers, tenure.rstrip("+"))
    names = [name.rstrip("+") if name == tenure else name for name in header]
    predict = model(names, train, features, (RESPONSE,))

    def spending_and_offers(row):
        return [row[at[spend]], row[at[offers]]]

    scales = ezr.Tbl([["Spend+", "PastAcceptances+"],
                      *(spending_and_offers(row) for row in train)])

    def current_rule(row):
        values = spending_and_offers(row)
        return ezr.ydist(scales, values) if "?" not in values else float("inf")

    def income_rule(row):
        income = row[at["INCOME"]]
        return -income if income != "?" else float("inf")

    contacts = max(1, len(test) // 5)
    print(f"We learned from {len(train):,} customer records and checked all three rules "
          f"on the same {len(test):,} other customers.")
    print(f"Each rule gets {contacts:,} mailings or calls (about one in five).")
    print("Our advice ranks customers by how often similar customers said yes. "
          "It matches on how recently they shopped, spending, earlier offers accepted "
          "and time as a customer.")
    print("We give spending and earlier offers accepted equal weight after putting "
          "them on the same scale. Ties use the shuffled customer order.")

    replies = []
    for label, priority in (
        ("Our advice", lambda row: -predict(row)[0]),
        ("Highest income", income_rule),
        ("High spending and past acceptances", current_rule),
    ):
        selected = sorted(test, key=priority)[:contacts]
        yes = sum(row[at[RESPONSE]] for row in selected)
        replies.append(yes)
        purchases = ezr.adds(
            sum(counts) if "?" not in counts else "?"
            for counts in ([row[at[name]] for name in CHANNELS] for row in selected)
        )
        days = ezr.adds(row[at[tenure]] for row in selected)
        print(f"\n{label} — {yes} of {contacts} said yes ({yes / contacts:.1%}).")
        if purchases.n:
            print(f"  Average recorded purchases across web, catalog and stores "
                  f"were {ezr.mid(purchases):.1f}.")
        if days.n:
            print(f"  Average time since enrollment was {ezr.mid(days):,.0f} days.")

    for question, baseline in zip(
        ("Is our advice better than contacting the highest-income customers?",
         "Does our advice find more responders than the current rule?"),
        replies[1:],
    ):
        gap = replies[0] - baseline
        result = (f"Yes, if the goal is more replies. It found {gap} more responders." if gap > 0 else
                  f"No. It found {-gap} fewer responders." if gap < 0 else
                  "Both rules found the same number of responders.")
        print(f"\n{question}\n{result}")

    print("\nThese figures come from one historical campaign. Purchase counts and "
          "time since enrollment describe past behavior. Future purchases, retention "
          "and the extra sales caused by outreach are unknown.")


if __name__ == "__main__":
    main()
