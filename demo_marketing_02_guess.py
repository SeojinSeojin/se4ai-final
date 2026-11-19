"""Estimate campaign response and channel purchases from similar customers."""

from pathlib import Path
from random import Random

import ezr


SIGNUP = {"INCOME", "KIDHOME", "TEENHOME", "AGE"}
CAMPAIGN = SIGNUP | {
    "RECENCY", "CUSTOMER_DAYS+", "NUMSTOREPURCHASES+", "NUMWEBPURCHASES+",
    "NUMCATALOGPURCHASES+", "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
    "ACCEPTEDCMP4", "ACCEPTEDCMP5",
}


def fit(source, rows, features, targets):
    names = [name.removesuffix("+") if name in features else name
             if name in targets else name + "X" for name in source.names]
    return ezr.Tbl([names, *rows])


def predict(model, customer):
    neighbors = sorted(model.rows, key=lambda row: ezr.xdist(model, customer, row))
    estimates = {}
    for column in model.y:
        known = [row[column.at] for row in neighbors if row[column.at] != "?"]
        summary = ezr.adds(known[:30], ezr.Col(column.txt))
        estimates[column.txt] = ezr.mid(summary) if summary.n else None
    return estimates


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    records = list(enumerate(source.rows, start=1))
    Random(42).shuffle(records)
    record, customer = records[0]
    training = [row for _, row in records[1:]]
    response = "RESPONSE+"
    channels = {
        "NUMSTOREPURCHASES+": "In store",
        "NUMWEBPURCHASES+": "Online",
        "NUMCATALOGPURCHASES+": "By catalog",
    }

    campaign = fit(source, training, CAMPAIGN, {response})
    signup = fit(source, training, SIGNUP, channels)
    rate = predict(campaign, customer)[response]
    purchases = predict(signup, customer)
    print(f"Example customer, record {record} (counting from 1 after the header).")
    print("This customer was set aside before fitting both estimates.")

    print("\nWould this customer say yes to the next campaign?")
    if rate is None:
        print("There are no known campaign responses to base a guess on.")
    else:
        answer = "Yes" if rate >= 0.5 else "No"
        print(f"{answer} is the best guess. {rate:.0%} of up to 30 similar")
        print("customers with a known outcome said yes in the recorded campaign.")
        print("For a limited call budget, put customers with higher estimates first.")

    print("\nHow often might a new sign-up shop with us?")
    print("Using only age, income and children and teens at home, here are")
    print("the average purchase counts of up to 30 similar customers per channel.")
    for target, label in channels.items():
        count = purchases[target]
        estimate = f"{count:.1f} purchases" if count is not None else "unavailable"
        print(f"  {label} — {estimate}")
    print("These estimates cover the purchase history recorded in the data.")
    print("The file does not specify a time window for the counts.")


if __name__ == "__main__":
    main()
