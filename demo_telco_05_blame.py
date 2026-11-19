"""Profile fiber churn and estimate churn differences by payment method."""

from collections import defaultdict
from math import exp, log1p
from statistics import median

import ezr
from demo_telco_01_remember import DATA, GROUPS
from demo_telco_03_remember import report


def fiber_profile(customers):
    print("What do fiber customers who left tend to have in common?")
    fiber = [row for row in customers if row["internetService"] == "Fiber_optic"]
    left, stayed = ([row for row in fiber if row["churn"] == status]
                    for status in ("Yes", "No"))
    if not left or not stayed:
        print("  Too few recorded outcomes to compare fiber customers.")
        return
    report("All fiber customers", ezr.adds(row["churn"] == "Yes" for row in fiber))
    print("  Share among fiber customers who left vs. those who stayed")
    for field, value in (
        ("contract", "Month_to_month"),
        ("techSupport", "No"),
        ("onlineSecurity", "No"),
        ("paymentMethod", "Electronic_check"),
    ):
        shares = [ezr.adds(row[field] == value for row in group if row[field] not in ("?", ""))
                  for group in (left, stayed)]
        if all(share.n for share in shares):
            print(f"    {GROUPS[field]} ({value.replace('_', ' ').lower()}) — "
                  f"{ezr.mid(shares[0]):.0%} vs. {ezr.mid(shares[1]):.0%}")
    tenure = [[row["tenure"] for row in group if row["tenure"] not in ("?", "")]
              for group in (left, stayed)]
    if all(tenure):
        print(f"  Median time as a customer was {median(tenure[0]):g} months for those who left "
              f"and {median(tenure[1]):g} months for those who stayed.")


def probability(score):
    if score >= 0:
        return 1 / (1 + exp(-score))
    odds = exp(score)
    return odds / (1 + odds)


def fit_logistic(columns, outcomes):
    # Coordinate Newton steps with a small ridge penalty for redundant inputs.
    scores = [0.0] * len(outcomes)
    weights = [0.0] * len(columns)
    for _ in range(250):
        largest_step = 0
        for j, column in enumerate(columns):
            penalty = 0 if j == 0 else 1
            gradient = -penalty * weights[j]
            curvature = penalty
            for i, value in column:
                chance = probability(scores[i])
                gradient += value * (outcomes[i] - chance)
                curvature += value * value * chance * (1 - chance)
            step = max(-1, min(1, gradient / curvature)) if curvature else 0
            weights[j] += step
            largest_step = max(largest_step, abs(step))
            for i, value in column:
                scores[i] += step * value
        if largest_step < 0.0001:
            break
    return scores, weights


def payment_comparison(header, customers):
    print("\nDoes payment method still matter after accounting for other customer details?")
    payment = "paymentMethod"
    fields = [field for field in header
              if not field.endswith("X") and field not in ("customerID", "churn", payment)]
    rows = [row for row in customers
            if all(row[field] not in ("", "?") for field in [*fields, payment])]
    methods = sorted({row[payment] for row in rows})
    if len(methods) < 2 or len({row["churn"] for row in rows}) < 2:
        print("  Too few complete records to compare payment methods.")
        return

    columns = [[(i, 1) for i in range(len(rows))]]
    for field in [*fields, payment]:
        values = [row[field] for row in rows]
        numeric = isinstance(ezr.Col(field), ezr.Num)
        # Tenure is recorded in months even though its header is lowercase.
        if numeric or field == "tenure":
            terms = (values, [log1p(value) for value in values]) if field == "tenure" else (values,)
            for series in terms:
                summary = ezr.adds(series)
                if spread := ezr.div(summary):
                    columns.append([(i, (value - ezr.mid(summary)) / spread)
                                    for i, value in enumerate(series)])
        else:
            levels = defaultdict(list)
            for i, value in enumerate(values):
                levels[value].append((i, 1))
            columns.extend(levels[level] for level in sorted(levels)[1:])

    outcomes = [row["churn"] == "Yes" for row in rows]
    scores, weights = fit_logistic(columns, outcomes)
    payment_weights = dict(zip(methods, [0, *weights[-(len(methods) - 1):]]))
    base = [score - payment_weights[row[payment]] for score, row in zip(scores, rows)]
    observed = defaultdict(ezr.Num)
    for row, left in zip(rows, outcomes):
        ezr.add(observed[row[payment]], left)
    adjusted = {
        method: ezr.mid(ezr.adds(probability(score + weight) for score in base))
        for method, weight in payment_weights.items()
    }

    print(f"  Used {len(rows):,} complete customer records in a logistic model. "
          f"Excluded {len(customers) - len(rows):,} with missing details.")
    print("  The adjusted rates estimate churn for the same mix of customers "
          "under each payment method, holding the other recorded details fixed.")
    for method in sorted(methods, key=adjusted.get, reverse=True):
        print(f"    {method.replace('_', ' ')} — {adjusted[method]:.1%} adjusted, "
              f"{ezr.mid(observed[method]):.1%} observed ({observed[method].n:,} customers)")
    highest, lowest = max(adjusted, key=adjusted.get), min(adjusted, key=adjusted.get)
    gap = 100 * (adjusted[highest] - adjusted[lowest])
    print(f"  Payment method was still associated with churn in this model. "
          f"The highest and lowest adjusted rates were {gap:.1f} percentage points apart. "
          "These records leave the effect of asking customers to switch payment methods unknown.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    customers = [dict(zip(header, row)) for row in source]
    customers = [row for row in customers if row["churn"] in ("Yes", "No")]
    fiber_profile(customers)
    payment_comparison(header, customers)


if __name__ == "__main__":
    main()
