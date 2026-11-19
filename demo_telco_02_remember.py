"""Report the highest monthly bills and observed churn by household group."""

from collections import Counter
from itertools import product

import ezr
from demo_telco_01_remember import SERVICES, readable


def main():
    source = ezr.csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    columns = {name: index for index, name in enumerate(next(source))}
    rows = list(source)

    bill = columns["MonthlyCharges-"]
    customer_id = columns["customerID"]
    ranked = sorted(
        (row for row in rows if isinstance(row[bill], (int, float))),
        key=lambda row: (-row[bill], row[customer_id]),
    )
    print("Who pays the highest monthly bills?")
    if ranked:
        cutoff = ranked[min(5, len(ranked)) - 1][bill]
        print("Top five customers by monthly bill, including any ties at fifth place.")
        for row in ranked:
            if row[bill] < cutoff:
                break
            internet = row[columns["internetService"]]
            internet = {"No": "No internet service", "?": "Internet service unknown"}.get(
                internet, readable(internet) + " internet"
            )
            active = [
                label.lower()
                for field, label in SERVICES.items()
                if field != "internetService" and row[columns[field]] == "Yes"
            ]
            services = ", ".join([internet, *active])
            print(f"  {row[customer_id]} pays ${row[bill]:,.2f}/month and has {services}.")
    else:
        print("No monthly bills are available.")

    print("\nHow often did customers leave, by partner and dependent status?")
    partner, dependents, churn = (columns[field] for field in ("partner", "dependents", "churn"))
    answers = ("Yes", "No")
    groups = Counter(
        (row[partner], row[dependents], row[churn])
        for row in rows
        if all(row[index] in answers for index in (partner, dependents, churn))
    )
    print("Rates use customers with recorded answers for all three fields.")
    for has_partner, has_dependents in product(answers, repeat=2):
        left = groups[has_partner, has_dependents, "Yes"]
        total = left + groups[has_partner, has_dependents, "No"]
        household = ("With" if has_partner == "Yes" else "Without") + " a partner"
        household += " and " + ("with" if has_dependents == "Yes" else "without") + " dependents"
        result = f"{left / total:.1%} ({left:,} of {total:,}) left" if total else "no records"
        print(f"  {household}, {result}.")
    print("These rates describe who left in this dataset.")


if __name__ == "__main__":
    main()
