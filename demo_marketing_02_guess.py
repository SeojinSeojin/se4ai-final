"""Estimate campaign response and purchase counts from comparable customers."""

from heapq import nsmallest
from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FIELDS = {
    "INCOME", "KIDHOME", "TEENHOME", "AGE",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW", "EDUCATION_2N CYCLE",
    "EDUCATION_BASIC", "EDUCATION_GRADUATION", "EDUCATION_MASTER",
    "EDUCATION_PHD",
}
CAMPAIGN_FIELDS = SIGNUP_FIELDS | {
    "RECENCY", "MNTTOTAL", "NUMDEALSPURCHASES", "NUMWEBPURCHASES",
    "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES", "NUMWEBVISITSMONTH",
    "ACCEPTEDCMPOVERALL", "CUSTOMER_DAYS",
}
CHANNELS = (
    ("NUMSTOREPURCHASES+", "in store"),
    ("NUMWEBPURCHASES+", "online"),
    ("NUMCATALOGPURCHASES+", "by catalog"),
)


def fit(header, rows, fields, targets):
    inputs = [
        name for name in header
        if not name.endswith("X") and name.rstrip("+-") in fields
    ]
    positions = [header.index(name) for name in inputs + list(targets)]
    # Roles are task-specific. Past purchase counts can inform the next call.
    names = [name.rstrip("+-") for name in inputs] + list(targets)
    table = ezr.Tbl([names])
    for row in rows:
        ezr.addRow(table, [row[i] for i in positions])
    return table, positions


def guess(table, positions, row):
    customer = [row[i] for i in positions[:len(table.x)]]
    neighbors = nsmallest(
        25, table.rows, key=lambda other: ezr.xdist(table, customer, other)
    )
    estimates = []
    for target in table.y:
        summary = ezr.Col(target.txt)
        for neighbor in neighbors:
            ezr.add(summary, neighbor[target.at])
        estimates.append(ezr.mid(summary) if summary.n else None)
    return estimates


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    rows = list(source)
    Random(42).shuffle(rows)
    split = len(rows) * 4 // 5
    training, test = rows[:split], rows[split:]

    response = "RESPONSE+"
    response_at = header.index(response)
    campaign, positions = fit(
        header, [row for row in training if row[response_at] != "?"],
        CAMPAIGN_FIELDS, [response],
    )
    prospects = [
        (guess(campaign, positions, row)[0], row[response_at])
        for row in test if row[response_at] != "?"
    ]
    prospects.sort(key=lambda result: result[0], reverse=True)
    shortlist = prospects[:max(1, len(prospects) // 10)]
    score, _ = shortlist[0]
    shortlist_rate = sum(actual for _, actual in shortlist) / len(shortlist)
    overall_rate = sum(actual for _, actual in prospects) / len(prospects)

    print("Will this customer say yes to the next campaign?")
    prediction = "Yes" if score >= 0.5 else "No"
    print(f"  Example customer at the top of the call list: {prediction}.")
    print(f"  {score:.0%} of similar past customers said yes.")
    print(f"  With room to call about 1 in 10 customers, start with the highest scores.")
    print(f"  In a check on {len(prospects)} customers kept out of training, "
          f"{shortlist_rate:.1%} of the top {len(shortlist)} said yes, "
          f"compared with {overall_rate:.1%} overall.")
    print("  This assumes the shopping and earlier campaign history is available before the call.")

    targets = [name for name, _ in CHANNELS]
    shopping, positions = fit(header, training, SIGNUP_FIELDS, targets)
    predictions = [guess(shopping, positions, row) for row in test]
    print("\nHow often might a new sign-up shop with us?")
    print("  Example based on a held-out customer's sign-up profile.")
    for i, (name, channel) in enumerate(CHANNELS):
        estimate = predictions[0][i]
        target_at = header.index(name)
        errors = [
            abs(predicted[i] - row[target_at])
            for predicted, row in zip(predictions, test)
            if predicted[i] is not None and row[target_at] != "?"
        ]
        if estimate is None:
            print(f"  {channel.capitalize()}: insufficient purchase history to estimate.")
        else:
            print(f"  {channel.capitalize()}: about {estimate:.1f} purchases "
                  f"(average error {sum(errors) / len(errors):.1f} purchases).")
    print("  These are counts on the dataset's reporting basis. "
          "The file gives no fixed forecast period.")


if __name__ == "__main__":
    main()
