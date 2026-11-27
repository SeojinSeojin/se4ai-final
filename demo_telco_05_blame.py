"""Profile fiber churn and estimate the adjusted association with payment method."""

from collections import Counter
from math import exp
from statistics import mean, median, pstdev

from demo_telco_01_remember import DATA, group_value, load_customers
from demo_telco_02_remember import MONTHLY
from demo_telco_03_remember import churn_summary


PAYMENT = "paymentMethod"
OUTCOME = "churn"


def show_fiber(customers):
    fiber = [row for row in customers if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row[OUTCOME] == "Yes"]
    stayed = [row for row in fiber if row[OUTCOME] == "No"]
    print("1. What do fiber customers who leave have in common?")
    print(f"  Fiber customers overall: {churn_summary(Counter(row[OUTCOME] for row in fiber))}")
    print("  Customers who left often had month-to-month contracts, shorter tenure,")
    print("  and were more likely to lack online security or tech support.")
    print("  Share among fiber customers who left vs. those who stayed:")
    for field, value, label in (
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("tenure", "0–12 months", "First year as a customer"),
        ("onlineSecurity", "No", "No online security"),
        ("techSupport", "No", "No tech support"),
        (PAYMENT, "Electronic_check", "Paid by electronic check"),
    ):
        rates = [mean(group_value(row, field) == value for row in group
                      if row[field] is not None) for group in (left, stayed)]
        print(f"    {label}: {rates[0]:.1%} vs. {rates[1]:.1%}")
    bills = [median(row[MONTHLY] for row in group if row[MONTHLY] is not None)
             for group in (left, stayed)]
    print(f"    Median monthly bill: ${bills[0]:.2f} vs. ${bills[1]:.2f}")


def probability(score):
    return 1 / (1 + exp(-score))


def fit_logistic(columns, outcomes):
    """Fit logistic regression by coordinate Newton updates with mild shrinkage."""
    scores = [0.0] * len(outcomes)
    probabilities = [0.5] * len(outcomes)
    coefficients = [0.0] * len(columns)
    for _ in range(500):
        largest_step = 0.0
        for j, column in enumerate(columns):
            penalty = float(j != 0)
            gradient = -penalty * coefficients[j]
            curvature = penalty
            for i, value in column:
                chance = probabilities[i]
                gradient += value * (outcomes[i] - chance)
                curvature += value * value * chance * (1 - chance)
            step = max(-1.0, min(1.0, gradient / curvature))
            coefficients[j] += step
            largest_step = max(largest_step, abs(step))
            for i, value in column:
                scores[i] += step * value
                probabilities[i] = probability(scores[i])
        if largest_step < 0.001:
            return coefficients, scores
    raise RuntimeError("Payment model did not converge")


def show_payment(customers):
    controls = [field for field in customers[0]
                if field not in {"customerID", OUTCOME, PAYMENT}]
    complete = [row for row in customers
                if all(row[field] is not None for field in (*controls, PAYMENT))]
    outcomes = [row[OUTCOME] == "Yes" for row in complete]
    columns = [[(i, 1.0) for i in range(len(complete))]]
    methods = sorted({row[PAYMENT] for row in complete})
    for field in (PAYMENT, *controls):
        values = [row[field] for row in complete]
        if (field[0].isupper() and field != "SeniorCitizen") or field == "tenure":
            numbers = list(map(float, values))
            center, scale = mean(numbers), pstdev(numbers) or 1
            columns.append([(i, (value - center) / scale)
                            for i, value in enumerate(numbers)])
        else:
            # Internet and phone service already identify these structural levels.
            categories = set(values) - {"No_internet_service", "No_phone_service"}
            for category in sorted(categories)[1:]:
                columns.append([(i, 1.0) for i, value in enumerate(values)
                                if value == category])

    coefficients, scores = fit_logistic(columns, outcomes)
    effects = dict(zip(methods, [0.0, *coefficients[1:len(methods)]]))
    baseline = [score - effects[row[PAYMENT]] for score, row in zip(scores, complete)]
    adjusted = {method: mean(probability(score + effect) for score in baseline)
                for method, effect in effects.items()}
    raw = {method: Counter(row[OUTCOME] for row in complete if row[PAYMENT] == method)
           for method in methods}

    print("\n2. Does payment method still matter after accounting for other customer details?")
    print(f"  Estimated churn from a logistic model across the same {len(complete):,} customer profiles.")
    print("  The model accounts for every other recorded customer characteristic,")
    print("  including contract, tenure, services, billing amounts, and demographics.")
    print("  Payment method                  Observed    Adjusted")
    for method in sorted(methods, key=adjusted.get, reverse=True):
        observed = raw[method]["Yes"] / raw[method].total()
        print(f"  {method.replace('_', ' '):30s}  {observed:8.1%}    {adjusted[method]:8.1%}")
    highest = max(adjusted, key=adjusted.get)
    lowest = min(adjusted, key=adjusted.get)
    gap = 100 * (adjusted[highest] - adjusted[lowest])
    print(f"  {highest.replace('_', ' ').capitalize()} had the highest adjusted churn,")
    print(f"  {gap:.1f} percentage points above {lowest.replace('_', ' ')}.")
    print("  Payment method is a useful risk signal. These records cannot tell us")
    print("  whether asking customers to switch payment methods would reduce churn.")


def main():
    customers = [row for row in load_customers(DATA) if row[OUTCOME] in {"Yes", "No"}]
    show_fiber(customers)
    show_payment(customers)


if __name__ == "__main__":
    main()
