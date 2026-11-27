"""Choose a discount pilot and benchmark senior churn by phone-line count."""

from demo_telco_01_remember import DATA, SERVICES, load_customers
from demo_telco_02_remember import MONTHLY
from demo_telco_03_remember import churn_summary
from demo_telco_07_blame import groups_by_account
from demo_telco_08_blame import churn_by


DEMOGRAPHICS = {
    "gender": {"Female": "Women", "Male": "Men"},
    "SeniorCitizen": {1: "Senior citizens", 0: "Non-senior customers"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def choose_discount(customers):
    print("1. Who should get the 10% monthly discount?")
    billed = [row for row in customers if row[MONTHLY] is not None and row[MONTHLY] > 0]
    candidates = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            segment = [row for row in billed if row[field] == value]
            cost = 0.10 * sum(row[MONTHLY] for row in segment)
            if cost:
                counts = churn_by(segment, lambda row: label)[label]
                candidates.append((counts["Yes"] / cost, label, counts, cost))
    if not candidates:
        print("There are no demographic groups with usable bills and churn records.")
        return

    score, label, counts, cost = max(candidates, key=lambda entry: entry[0])
    print(f"Pilot the discount with {label.lower()}. Their past churn was {churn_summary(counts)}.")
    print(f"Covering the whole group at the recorded bills would cost ${cost:,.0f} per month.")
    print(f"This group had the most past departures per $1,000 of monthly discount cost "
          f"({1000 * score:.1f}) across age, gender, partner and dependent groups.")
    print("That ranking assumes the offer prevents a similar share of would-be departures "
          "in each group. Keep a randomly chosen group on regular pricing to measure "
          "how many departures the discount actually prevents.")


def compare_senior_lines(customers):
    print("\n2. How much would a free extra phone line reduce senior churn?")
    seniors = [row for row in customers if row["SeniorCitizen"] == 1
               and row["phoneService"] == "Yes" and row["multipleLines"] in {"No", "Yes"}]
    counts = churn_by(seniors, lambda row: row["multipleLines"])
    print(f"Past churn for seniors with one line was {churn_summary(counts['No'])}.")
    print(f"Past churn for seniors with multiple lines was {churn_summary(counts['Yes'])}.")

    services = tuple(field for field in SERVICES if field != "multipleLines")
    fields = (*services, "contract", "tenure", "paymentMethod")
    known = [row for row in seniors if all(row[field] is not None for field in fields)]
    single_left = multiple_left = covered = 0
    for group in groups_by_account(known, services):
        lines = churn_by(group, lambda row: row["multipleLines"])
        if not lines["No"] or not lines["Yes"]:
            continue
        single_count = sum(lines["No"].values())
        covered += single_count
        single_left += lines["No"]["Yes"]
        multiple_left += single_count * lines["Yes"]["Yes"] / sum(lines["Yes"].values())

    if covered:
        single, multiple = single_left / covered, multiple_left / covered
        print(f"For {covered:,} one-line seniors with comparable multi-line peers, "
              f"churn was {single:.1%} versus {multiple:.1%} "
              f"({100 * (multiple - single):+.1f} percentage points for multiple lines).")
        print("Peers had the same other services, contract and payment method "
              "and similar time as customers.")
    print("The effect of giving away a line is unknown because these records contain "
          "no free-line offer results. Test the offer with randomly selected one-line "
          "seniors and compare their churn with a group on the current plan.")


def main():
    customers = [row for row in load_customers(DATA) if row["churn"] in {"Yes", "No"}]
    choose_discount(customers)
    compare_senior_lines(customers)


if __name__ == "__main__":
    main()
