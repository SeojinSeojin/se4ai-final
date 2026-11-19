"""Choose a discount pilot audience and assess the evidence for a free line."""

from demo_telco_01_remember import read_customers
from demo_telco_02_remember import MONTHLY_CHARGES
from demo_telco_03_remember import churn_by, show_rate
from demo_telco_07_blame import SERVICES, compare, show_churn

DISCOUNT = 0.10
DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def choose_discount(customers):
    print("Who should get the 10% monthly discount?")
    candidates = []
    for field, labels in DEMOGRAPHICS.items():
        rates = churn_by(customers, field)
        for value, label in labels.items():
            if value in rates:
                cost = DISCOUNT * sum(c[MONTHLY_CHARGES] for c in customers if c[field] == value)
                if cost > 0:
                    stats = rates[value]
                    candidates.append((stats[1] / cost, label, stats, cost))

    if not candidates:
        print("  There are too few known bills and churn records to rank audiences.")
        return

    candidates.sort(reverse=True)
    _, audience, _, _ = candidates[0]
    print(f"  Start with {audience.lower()}.")
    print("  On a limited budget, we ranked audiences by past departures per $1,000 of")
    print("  monthly discounts, assuming the offer prevents the same share of departures")
    print("  in every audience. Costs below apply the discount to every bill in each")
    print("  historical audience. The groups overlap and are alternatives.")
    for score, label, (rate, _, total), cost in candidates:
        print(f"  {label}: {total:,} customers, {rate:.1%} left, ${cost:,.0f}/month,"
              f" {score * 1000:.1f} past departures per $1,000.")
    print("  The records contain no discount trial. Test this audience against a randomly")
    print("  selected group at the regular price to measure how many departures it prevents.")


def assess_free_line(customers):
    print("\nWould a free additional phone line help senior citizens stay?")
    seniors = [c for c in customers if c["SeniorCitizen"] == 1
               and c["phoneService"] == "Yes" and c["multipleLines"] in ("No", "Yes")]
    rates = churn_by(seniors, "multipleLines")
    for value, label in (("No", "Seniors with one line"), ("Yes", "Seniors with multiple lines")):
        if value in rates:
            show_rate(label, rates[value])

    other_services = tuple(field for field in SERVICES if field != "multipleLines")
    comparable = [c for c in seniors if all(c[field] is not None for field in other_services)]
    count, churn, _ = compare(comparable, other_services, lambda c: c["multipleLines"] == "Yes",
                              include_bill=True)
    if churn is not None:
        print(f"  The comparison used {count:,} seniors with matching other services and")
        print("  accounted for monthly bills, contract, tenure, billing and household details.")
    show_churn("With multiple lines versus one line", churn)
    print("  The actual improvement from a free line is unknown. These records show who")
    print("  already had multiple lines. A trial among seniors with one line would measure")
    print("  the effect of offering the extra line for free.")


def main():
    customers = [c for c in read_customers() if c["churn"] in ("Yes", "No")
                 and c[MONTHLY_CHARGES] is not None]
    choose_discount(customers)
    assess_free_line(customers)


if __name__ == "__main__":
    main()
