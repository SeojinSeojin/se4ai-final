"""Choose a discount pilot group and compare phone-line churn among seniors."""

from collections import defaultdict

import ezr
from demo_telco_01_remember import DATA, MIN_GROUP
from demo_telco_03_remember import describe
from demo_telco_07_blame import compare


DEMOGRAPHICS = {
    "gender": {"Female": "Women", "Male": "Men"},
    "SeniorCitizen": {1: "Senior citizens", 0: "Non-seniors"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}
DISCOUNT = 0.10


def choose_discount(customers):
    print("Who should get the 10% monthly discount?")
    print("  For a fixed budget, I ranked demographic groups by historical churn")
    print("  per dollar of monthly discount, assuming the offer prevents the same")
    print("  share of would-be departures in each group.")
    ranked = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [row for row in customers if row[field] == value
                     and isinstance(row["MonthlyCharges-"], (int, float))]
            if len(group) >= MIN_GROUP:
                outcomes = [row["churn"] == "Yes" for row in group]
                cost = DISCOUNT * sum(row["MonthlyCharges-"] for row in group)
                if cost > 0:
                    ranked.append((sum(outcomes) / cost, label, outcomes, cost))

    if not ranked:
        print("  There are too few usable records to rank the groups.")
        return
    score, label, outcomes, cost = max(ranked, key=lambda item: item[0])
    print(f"  Test the discount first with {label.lower()}.")
    describe(label, outcomes)
    print(f"  The discount averages ${cost / len(outcomes):,.2f} per customer per month")
    print(f"  and would cost ${cost:,.2f} per month for a group this size.")
    print(f"  This group had {score * 1000:.1f} historical departures per $1,000")
    print("  of monthly discount cost, the highest among the groups compared.")
    print("  Use a randomly selected comparison group to measure how many departures")
    print("  the discount actually prevents before rolling it out.")


def senior_lines(customers):
    print("\nWould a free additional phone line help retain senior citizens?")
    outcomes = defaultdict(list)
    matched = defaultdict(lambda: defaultdict(list))
    for row in customers:
        lines = row["multipleLines"]
        if row["SeniorCitizen"] != 1 or row["phoneService"] != "Yes" or lines not in ("Yes", "No"):
            continue
        left = row["churn"] == "Yes"
        outcomes[lines].append(left)
        contract, tenure, internet = (row[key] for key in ("contract", "tenure", "internetService"))
        if "?" not in (contract, tenure, internet):
            matched[contract, (tenure - 1) // 12, internet][lines].append(left)

    for key, label in (("No", "Seniors with one line"), ("Yes", "Seniors with multiple lines")):
        if outcomes[key]:
            describe(label, outcomes[key])
    print("  I compared seniors with the same contract type, internet service and")
    print("  12-month tenure band.")
    compare("Seniors with multiple lines", matched, "Yes", "No")
    print("  The records show existing line choices. The churn improvement from a")
    print("  free second line is unknown. A randomized offer to seniors with one")
    print("  line would measure the effect on the customers eligible for the offer.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    churn = header.index("churn")
    customers = [dict(zip(header, row)) for row in source if row[churn] in ("Yes", "No")]
    choose_discount(customers)
    senior_lines(customers)


if __name__ == "__main__":
    main()
