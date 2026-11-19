"""Estimate how two retention offers might perform using historical churn."""

from collections import defaultdict
from statistics import mean, pstdev

from demo_telco_01_remember import DATA, read_customers
from demo_telco_05_blame import CHURN, fit_logistic, predictors, probability
from demo_telco_06_blame import BILL
from demo_telco_07_blame import BUNDLE

DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}
LINES = "multipleLines"
CONTROLS = (*DEMOGRAPHICS, "contract", "tenure", "paymentMethod",
            *(name for name in BUNDLE if name not in ("phoneService", LINES)))


def choose_discount(rows, scores, price_per_dollar):
    groups = defaultdict(list)
    for row, score in zip(rows, scores):
        cost = 0.10 * row[BILL]
        reduction = probability(score) - probability(score - cost * price_per_dollar)
        for name, labels in DEMOGRAPHICS.items():
            groups[labels[row[name]]].append((cost, reduction, row[CHURN] == "Yes"))

    print("1. Who should get the 10% monthly discount?")
    ranked = []
    pilot_candidates = []
    for label, group in groups.items():
        costs, reductions, departures = zip(*group)
        cost, saved = sum(costs), sum(reductions)
        ranked.append((saved / cost, label, len(group), cost, saved))
        pilot_candidates.append((sum(departures) / cost, label, len(group), cost,
                                 mean(departures)))
    efficiency, label, count, cost, saved = max(ranked)
    if efficiency <= 0:
        print("  The model gives no demographic a projected churn reduction from the discount.")
        _, label, count, cost, churn = max(pilot_candidates)
        print(f"  If you test one group, start with {label.lower()}. They had the most "
              "historical departures per dollar of discount, a useful starting point "
              "if the offer prevents the same share of departures in each group.")
        print(f"  Their observed churn was {churn:.1%}. Offering the discount to all "
              f"{count:,} would cost about ${cost:,.0f} per month at their recorded bills.")
        print("  Randomly offer the discount to some customers in that group and compare "
              "their churn with customers who keep their current price.")
        return
    print(f"  Start with {label.lower()}. This group had the largest modeled churn reduction "
          "per discount dollar among the age, gender, partner and dependent groups.")
    print(f"  Covering all {count:,} customers in that group would cost about "
          f"${cost:,.0f} per month at their recorded bills.")
    print(f"  The model projects a {100 * saved / count:.2f}-percentage-point drop in churn "
          f"(about {saved:.1f} fewer departures over the period represented by the churn records).")
    print("  This assumes a lower bill works like the lower bills seen for similar customers. "
          "Use a small randomized pilot to measure actual savings before expanding.")


def estimate_free_line(rows, scores, line_effect):
    print("\n2. How much could a free second line reduce senior churn?")
    eligible = [score for row, score in zip(rows, scores)
                if row["SeniorCitizen"] == 1 and row[LINES] == "No"]
    if not eligible:
        print("  There are too few eligible senior customers to estimate a change.")
        return
    before = mean(map(probability, eligible))
    after = mean(probability(score + line_effect) for score in eligible)
    print(f"  For the {len(eligible):,} seniors with one phone line, modeled churn goes "
          f"from {before:.1%} to {after:.1%} if everyone adds a line and their bills stay the same.")
    print(f"  That is a {abs(100 * (after - before)):.2f}-percentage-point "
          f"{'drop' if after <= before else 'increase'} among eligible seniors.")
    print("  The records show who already had extra lines. The effect of a free offer "
          "and how many seniors would accept it remain unknown.")


def main():
    rows = [row for _, row in read_customers(DATA)
            if row[CHURN] in ("Yes", "No") and row[BILL] is not None and row[BILL] > 0
            and row[LINES] in ("Yes", "No", "No_phone_service")
            and all(row[name] is not None for name in CONTROLS)
            and all(row[name] in labels for name, labels in DEMOGRAPHICS.items())]
    bills = [row[BILL] for row in rows]
    if len(set(bills)) < 2 or len({row[CHURN] for row in rows}) < 2:
        print("There are too few complete records to estimate either offer.")
        return

    # Keep the price and line coefficients last so offer changes can reuse the fitted scores.
    columns = [[1.0] * len(rows), *predictors(rows, (*CONTROLS, BILL), ()),
               [row[LINES] == "No_phone_service" for row in rows],
               [row[LINES] == "Yes" for row in rows]]
    scores, weights = fit_logistic(columns, [row[CHURN] == "Yes" for row in rows])
    choose_discount(rows, scores, weights[-3] / pstdev(bills))
    estimate_free_line(rows, scores, weights[-1])


if __name__ == "__main__":
    main()
