"""Choose a discount pilot and assess a free second line for seniors."""

from collections import defaultdict

from demo_telco_01_remember import DATA, load_customers, tenure_group
from demo_telco_03_remember import churn_by, print_rate
from demo_telco_07_blame import BILL, churn_gap, within_groups


DEMOGRAPHICS = {
    "SeniorCitizen": {1: "senior citizens", 0: "non-senior customers"},
    "partner": {"Yes": "customers with partners", "No": "customers without partners"},
    "dependents": {"Yes": "customers with dependents", "No": "customers without dependents"},
    "gender": {"Female": "women", "Male": "men"},
}


def choose_discount(customers):
    print("Who should get the 10% monthly discount?")
    billed = [row for row in customers if row[BILL] is not None]
    options = []
    for field, labels in DEMOGRAPHICS.items():
        rates = churn_by(billed, field)
        for value, label in labels.items():
            bills = [row[BILL] for row in billed
                     if row[field] == value and row["churn"] == "No"]
            cost = 0.10 * sum(bills)
            if cost > 0:
                left, total = rates[value]
                rate = left / total
                options.append((len(bills) * rate / cost, label, len(bills), cost, rate))

    if not options:
        print("There are too few recorded bills to compare discount costs.")
        return

    _, label, count, cost, rate = max(options)
    print(f"Start with {label}. In the records, {rate:.1%} of this group left. "
          f"A 10% discount for all {count:,} accounts that stayed would cost "
          f"about ${cost:,.0f} per month at their recorded bills.")
    print("This group gives the most historical churn risk per discount dollar among "
          "the age, gender and household groups compared, assuming the discount "
          "would prevent the same share of departures in each group.")
    print("Test the discount against a randomly selected no-offer group before "
          "rolling it out. The records contain no discount trial to show how many "
          "customers would actually stay because of the offer.")


def assess_second_line(customers):
    print("\nWould a free second line reduce churn among seniors?")
    seniors = [row for row in customers if row["SeniorCitizen"] == 1
               and row["phoneService"] == "Yes" and row["multipleLines"] in ("Yes", "No")]
    rates = churn_by(seniors, "multipleLines")
    for value, label in (("No", "One line"), ("Yes", "Multiple lines")):
        if value in rates:
            print_rate(label, rates[value])

    groups = defaultdict(list)
    for row in seniors:
        if None not in (row["contract"], row["tenure"], row["internetService"]):
            key = row["contract"], tenure_group(int(row["tenure"])), row["internetService"]
            groups[key].append((row["multipleLines"] == "Yes", row["churn"] == "Yes"))

    comparison = within_groups(groups)
    if comparison:
        lines, departures = comparison
        print(f"Among {len(lines):,} seniors in comparable groups, having multiple "
              f"lines was associated with a change of {churn_gap(lines, departures, 1)} "
              "in churn. The groups shared the same contract type, tenure band "
              "and internet plan.")
    else:
        print("There were too few comparable seniors to estimate a churn gap.")

    print("The churn improvement from a free line is unknown. The records show "
          "which customers had multiple lines. A randomized offer to seniors with "
          "one line would measure the effect of adding a line for free.")


def main():
    customers = [row for _, row in load_customers(DATA) if row["churn"] in ("Yes", "No")]
    choose_discount(customers)
    assess_second_line(customers)


if __name__ == "__main__":
    main()
