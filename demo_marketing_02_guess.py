"""Estimate campaign response and channel purchases from similar customers."""

from pathlib import Path
from random import Random

import ezr


PROFILE = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CAMPAIGNS = tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))
CHANNELS = {
    "In store": "NUMSTOREPURCHASES+",
    "Online": "NUMWEBPURCHASES+",
    "By catalog": "NUMCATALOGPURCHASES+",
}


def fit(names, rows, inputs, targets):
    columns = [names.index(name) for name in (*inputs, *targets)]
    return ezr.Tbl([
        [names[i] for i in columns],
        *([row[i] for i in columns] for row in rows),
    ])


def guess(table, profile, target, neighbors=25):
    nearest = sorted(
        (row for row in table.rows if row[target.at] != "?"),
        key=lambda row: ezr.xdist(table, profile, row),
    )[:neighbors]
    return ezr.mid(ezr.adds(row[target.at] for row in nearest)) if nearest else None


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    names = next(source)
    customers = list(enumerate(source, start=1))
    Random(42).shuffle(customers)
    (number, customer), *others = customers
    history = [row for _, row in others]

    campaign = fit(names, history, PROFILE + CAMPAIGNS, ("RESPONSE+",))
    response = guess(campaign, [customer[names.index(c.txt)] for c in campaign.x],
                     campaign.y[0])
    print(f"Should we call customer row {number} about the next campaign?")
    if response is None:
        print("There are no recorded responses to base a call decision on.")
    else:
        decision = "Yes, prioritize a call." if response > 0.5 else "No, save the call budget."
        print(decision)
        print(f"{response:.0%} of the closest customers with a recorded response "
              "said yes to the last campaign.")
    print("This estimate uses the customer profile and responses to five earlier campaigns.")
    print("It assumes the next offer is comparable to the last one.")

    shopping = fit(names, history, PROFILE, tuple(CHANNELS.values()))
    profile = [customer[names.index(name)] for name in PROFILE]
    print(f"\nHow often might a new signup with row {number}'s profile shop?")
    print("Estimated purchases over the period covered by the purchase records.")
    print("The file gives no time unit for those counts.")
    for label, target in zip(CHANNELS, shopping.y):
        estimate = guess(shopping, profile, target)
        count = "unknown" if estimate is None else f"{estimate:.1f} purchases"
        print(f"  {label} — {count}")
    print("These estimates use only age, income and household counts for children and teens.")
    print("\nEach estimate uses up to 25 similar customers. "
          "The example customer was held out of the comparison group.")
    print("Customer row numbers start at 1 after the header.")


if __name__ == "__main__":
    main()
