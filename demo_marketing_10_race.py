"""Compare targeting rules at the same contact budget on held-out customers."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

import ezr


FOLDS = 5
CONTACT_SHARE = 0.20
PURCHASES = (
    "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+",
    "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
)
RESPONSE = "RESPONSE+"
TENURE = "CUSTOMER_DAYS+"
COMPLAINT = "COMPLAIN-"
CUSTOMER_GOALS = (*PURCHASES, RESPONSE, TENURE, COMPLAINT)


def number(value):
    """Put unknown baseline values below known ones."""
    return float("-inf") if value == "?" else value


def current_rule(rows, spend, accepted):
    """Weight spending and past acceptances equally by percentile rank."""
    values = [sorted(number(row[i]) for row in rows) for i in (spend, accepted)]

    def score(row):
        return sum(
            (bisect_left(pool, number(row[i])) + bisect_right(pool, number(row[i])))
            / (2 * len(pool))
            for i, pool in zip((spend, accepted), values)
        )

    return score


def model(names, training, goals, excluded=()):
    """Fit an ezr tree using just the requested outcomes."""
    header = [
        name if name in goals or name.endswith("X")
        else name.removesuffix("+").removesuffix("-") + ("X" if name in excluded else "")
        for name in names
    ]
    # ezr's goal-distance calculation needs observed outcomes during fitting.
    positions = [names.index(name) for name in goals]
    table = ezr.Tbl([header])
    for row in training:
        if all(row[i] != "?" for i in positions):
            ezr.addRow(table, row)
    return table, ezr.ranker(table)


def compare(names, rows):
    income, spend, accepted, response, tenure, complaint = (
        names.index(name) for name in (
            "INCOME", "MNTTOTAL", "ACCEPTEDCMPOVERALL", RESPONSE, TENURE, COMPLAINT
        )
    )
    purchase_positions = [names.index(name) for name in PURCHASES]
    results = defaultdict(list)
    contacts = 0
    for fold in range(FOLDS):
        test = rows[fold::FOLDS]
        training = [row for i, row in enumerate(rows) if i % FOLDS != fold]
        budget = round(CONTACT_SHARE * len(test))
        contacts += budget
        # Keep spending summaries out of the purchase-history comparison.
        goals, customer_score = model(
            names, training, CUSTOMER_GOALS,
            excluded=tuple(name for name in names if name.startswith(("MNT", "Z_"))),
        )
        _, response_score = model(names, training, (RESPONSE,))
        for label, score, descending in (
            ("Richest customers", lambda row: number(row[income]), True),
            ("Purchase and loyalty model", customer_score, False),
            ("Current rule", current_rule(test, spend, accepted), True),
            ("Response model", response_score, False),
        ):
            selected = sorted(test, key=score, reverse=descending)[:budget]
            for row in selected:
                distance = (ezr.ydist(goals, row)
                            if all(row[col.at] != "?" for col in goals.y) else None)
                purchases = (sum(row[i] for i in purchase_positions)
                             if all(row[i] != "?" for i in purchase_positions) else None)
                results[label].append((distance, purchases, row[response],
                                       row[tenure], row[complaint]))
    return contacts, results


def average(records, index):
    return mean(record[index] for record in records if record[index] not in ("?", None))


def responders(records):
    return sum(record[2] == 1 for record in records)


def main():
    source = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    names, *rows = ezr.csv(str(source))
    Random(ezr.the.Seed).shuffle(rows)
    ezr.the.Leaf = 35
    contacts, results = compare(names, rows)

    print(f"Contact budget assumed to be 20%. Each rule gets {contacts} contacts "
          f"across {len(rows):,} customers.")
    print("The models were trained on four groups and tested on the fifth, in rotation.")
    print()
    print("1. Is the purchase and loyalty model better than calling the richest customers?")
    rich = results["Richest customers"]
    broad = results["Purchase and loyalty model"]
    rich_distance, broad_distance = average(rich, 0), average(broad, 0)
    if broad_distance < rich_distance:
        print("Yes on the combined score. The individual results show the trade-offs:")
    elif broad_distance > rich_distance:
        print("No. The richest customers did better on the combined measure.")
    else:
        print("The two rules tied on the combined measure.")
    for label, records in (
        ("Richest customers", rich), ("Purchase and loyalty model", broad)
    ):
        print(f"  {label} — {average(records, 1):.1f} recorded purchases per person, "
              f"{responders(records)} responders, {average(records, 3):,.0f} days "
              f"as a customer on average, {average(records, 4):.1%} with complaints.")
    print("The combined score measures the average gap from the best outcome, giving "
          "equal weight to each of four scaled purchase counts, response, tenure and "
          "complaints. Tenure is a proxy for whether customers stay.")
    print()
    print("2. Does the response model find more responders than the current rule?")
    current = responders(results["Current rule"])
    predicted = responders(results["Response model"])
    if predicted > current:
        print(f"Yes. The response model found {predicted - current} more responders.")
    elif predicted < current:
        print(f"No. The response model found {current - predicted} fewer responders.")
    else:
        print("The two rules found the same number of responders.")
    print(f"  Current rule (equal weight on spending and past campaign acceptances) "
          f"— {current}/{contacts} ({current / contacts:.1%}).")
    print(f"  Response model — {predicted}/{contacts} ({predicted / contacts:.1%}).")
    print()
    print("This is a check on historical records. It assumes the model inputs were "
          "available before the scored campaign. Future sales, retention and the "
          "extra effect of making contact were not measured.")


if __name__ == "__main__":
    main()
