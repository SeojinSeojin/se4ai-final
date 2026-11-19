"""Recommend a discount audience and compare churn among seniors by line count."""

from collections import Counter, defaultdict

from demo_marketing_01_remember import load_moot
from demo_telco_01_remember import DATA
from demo_telco_04_remember_guess import BILL, peer_group
from demo_telco_05_blame import OUTCOME
from demo_telco_07_blame import compare

DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-senior customers", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def choose_discount(customers):
    print("Who should get the 10% monthly discount?")
    ranked = []
    for field, labels in DEMOGRAPHICS.items():
        history = defaultdict(Counter)
        monthly_cost = Counter()
        for row in customers:
            value = row.get(field)
            if value in labels:
                history[value][row[OUTCOME]] += 1
                if row[OUTCOME] == "No" and BILL in row:
                    monthly_cost[value] += 0.10 * row[BILL]

        for value, cost in monthly_cost.items():
            counts = history[value]
            rate = counts["Yes"] / counts.total()
            active = counts["No"]
            if cost > 0:
                ranked.append((rate * active / cost, labels[value], rate, active, cost))

    if not ranked:
        print("There are too few records with known bills to pick a group.")
        return

    _, label, rate, active, cost = max(ranked)
    print(f"Start with {label.lower()}. Their historical churn was {rate:.1%}. "
          f"Giving the full group the discount would cost about ${cost:,.0f} per month "
          f"across {active:,} accounts recorded as still with us.")
    print("I compared groups by senior status, gender, partner status and dependent status. "
          "I ranked them by historical churn risk per discount dollar, assuming the "
          "discount prevents the same share of would-be departures in every group. "
          "The records give no measured response to a 10% discount.")


def compare_senior_lines(customers):
    print("\nHow much would a free second line reduce senior churn?")
    groups = defaultdict(list)
    for row in customers:
        if (row.get("SeniorCitizen") != 1 or row.get("phoneService") != "Yes"
                or row.get("multipleLines") not in ("Yes", "No") or BILL not in row):
            continue
        peers = peer_group(row)
        if None not in peers:
            groups[(*peers, row[BILL] // 5)].append(row)

    print("I compared seniors with one line and seniors with multiple lines who had "
          "the same contract type, tenure band, internet service and $5 monthly bill band.")
    compare(
        "One line versus multiple lines",
        groups,
        lambda group: ([row for row in group if row["multipleLines"] == "No"],
                       [row for row in group if row["multipleLines"] == "Yes"]),
    )
    print("That comparison reflects existing service choices. How much churn a free "
          "second line would prevent is unknown. A randomized offer to seniors with one "
          "line would measure the improvement.")


def main():
    customers = [row for _, row in load_moot(DATA) if row.get(OUTCOME) in ("Yes", "No")]
    choose_discount(customers)
    compare_senior_lines(customers)


if __name__ == "__main__":
    main()
