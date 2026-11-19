"""Choose a discount pilot and benchmark a second-line offer."""

import ezr
from demo_telco_01_remember import DATA
from demo_telco_07_blame import BILL, compare


DEMOGRAPHICS = {
    "Senior citizens": {"SeniorCitizen": 1},
    "Non-seniors": {"SeniorCitizen": 0},
    "Women": {"gender": "Female"},
    "Men": {"gender": "Male"},
    "Customers with a partner": {"partner": "Yes"},
    "Customers without a partner": {"partner": "No"},
    "Customers with dependents": {"dependents": "Yes"},
    "Customers without dependents": {"dependents": "No"},
    "Customers with neither a partner nor dependents": {"partner": "No", "dependents": "No"},
}


def choose_discount(customers):
    ranked = []
    for label, profile in DEMOGRAPHICS.items():
        group = [row for row in customers if isinstance(row[BILL], (int, float))
                 and row[BILL] > 0
                 and all(row[field] == value for field, value in profile.items())]
        if group:
            churn = ezr.adds(row["churn"] == "Yes" for row in group)
            cost = 0.10 * sum(row[BILL] for row in group)
            ranked.append((1000 * ezr.mid(churn) * churn.n / cost, label, churn, cost))

    print("Who should get the 10% monthly discount?")
    if not ranked:
        print("  No demographic had usable monthly bills and churn records.")
        return
    score, label, churn, cost = max(ranked, key=lambda result: result[0])
    print(f"  Start with {label.lower()}. In the records, {ezr.mid(churn):.1%} "
          f"of these {churn.n:,} customers left.")
    print(f"  At the recorded bills, offering it to a group this size would cost "
          f"${cost:,.0f} per month if everyone received it.")
    print(f"  This group ranked first across the age, gender and household groups tested, "
          f"with {score:.1f} past departures per $1,000 in monthly discounts.")
    print("  That ranking assumes the discount would prevent the same fraction of "
          "would-be departures in each group. The records contain no results "
          "for this offer. Use a randomly selected comparison group to measure "
          "how many customers the discount actually keeps.")


def second_line(customers):
    seniors = [row for row in customers if row["SeniorCitizen"] == 1
               and row["phoneService"] == "Yes" and row["multipleLines"] in ("Yes", "No")
               and all(row[field] not in ("?", "")
                       for field in ("contract", "internetService", "tenure", BILL))]
    print("\nWould a free additional phone line reduce churn among seniors?")
    print("  Here is the historical comparison among seniors with phone service, "
          "grouped by contract, internet service, year of tenure and $5 monthly bill band.")
    compare(seniors, ("contract", "internetService"),
            lambda group: lambda row: row["multipleLines"] == "Yes",
            ("Multiple lines", "One line"), same_bill=True)
    print("  The dataset records existing lines but has no results from a free-line "
          "offer. The improvement from offering one to seniors with a single line "
          "is unknown. A randomized offer to those seniors would measure it.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    churn = header.index("churn")
    customers = [dict(zip(header, row)) for row in source if row[churn] in ("Yes", "No")]
    choose_discount(customers)
    second_line(customers)


if __name__ == "__main__":
    main()
