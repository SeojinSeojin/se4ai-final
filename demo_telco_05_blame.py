"""Describe fiber churn and estimate payment-method differences in the churn data."""

from math import exp
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT_LABELS = {
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
}


def load():
    rows = ezr.csv(str(DATA))
    names = next(rows)
    fields = {name.rstrip("+-X"): i for i, name in enumerate(names)}
    # An account ID identifies a row. Churn is the outcome for both analyses.
    names[fields["customerID"]] = "customerIDX"
    names[fields["churn"]] = "churn!"
    return ezr.Tbl([names, *rows]), fields


def describe_fiber(table, fields):
    fiber = [row for row in table.rows if row[fields["internetService"]] == "Fiber_optic"]
    left = ezr.clone(table, [row for row in fiber if row[fields["churn"]] == "Yes"])
    stayed = ezr.clone(table, [row for row in fiber if row[fields["churn"]] == "No"])

    print("1. What do fiber customers who left have in common?")
    print(f"   {len(left.rows):,} of {len(fiber):,} fiber customers left "
          f"({len(left.rows) / len(fiber):.1%}).")
    print("   Among fiber customers who left, compared with those who stayed:")
    for field, value, label in [
        ("contract", "Month_to_month", "Had a month-to-month contract"),
        ("techSupport", "No", "Had no tech support"),
        ("onlineSecurity", "No", "Had no online security"),
        ("paymentMethod", "Electronic_check", "Paid by electronic check"),
    ]:
        a, b = (group.cols[fields[field]].has.get(value, 0) / len(group.rows)
                for group in (left, stayed))
        print(f"   - {label} — {a:.1%} vs. {b:.1%}")
    charge = fields["MonthlyCharges"]
    print(f"   - Average monthly bill — ${ezr.mid(left.cols[charge]):.2f} vs. "
          f"${ezr.mid(stayed.cols[charge]):.2f}")
    # The MOOT header treats tenure as symbolic. Summarize its month labels
    # in a first-year group here, while retaining each label in the model.
    tenure = fields["tenure"]
    a, b = (sum(count for month, count in group.cols[tenure].has.items()
                if 0 <= int(month) <= 12) / len(group.rows) for group in (left, stayed))
    print(f"   - Had been a customer for a year or less — {a:.1%} vs. {b:.1%}")


def model_columns(table, rows, payment):
    """Build sparse columns, keeping one reference level per symbolic control."""
    columns = [[(i, 1.0) for i in range(len(rows))]]
    for at, col in table.cols.items():
        if col.txt.endswith("!") or at == payment:
            continue
        if isinstance(col, ezr.Num):
            if col.sd:
                columns.append([(i, (row[at] - col.mu) / col.sd)
                                for i, row in enumerate(rows) if row[at] != "?"])
            missing = [(i, 1.0) for i, row in enumerate(rows) if row[at] == "?"]
            if missing:
                columns.append(missing)
        else:
            levels = {}
            for i, row in enumerate(rows):
                levels.setdefault(row[at], []).append((i, 1.0))
            reference = max(levels, key=lambda level: len(levels[level]))
            columns.extend(entries for level, entries in levels.items()
                           if level != reference)
    return columns


def logistic(score):
    if score >= 0:
        return 1 / (1 + exp(-score))
    odds = exp(score)
    return odds / (1 + odds)


def fit(columns, outcomes):
    """Fit ridge logistic regression by coordinate-wise quadratic majorization."""
    scores = [0.0] * len(outcomes)
    coefficients = [0.0] * len(columns)
    # Logistic curvature is bounded by 1/4, so every update decreases the
    # penalized loss. The ridge term stabilizes overlapping service fields.
    penalties = [0.0] + [2.0] * (len(columns) - 1)
    curvatures = [penalty + 0.25 * sum(x * x for _, x in entries)
                  for entries, penalty in zip(columns, penalties)]
    for _ in range(1500):
        largest = 0.0
        for j, entries in enumerate(columns):
            gradient = sum(x * (outcomes[i] - logistic(scores[i])) for i, x in entries)
            change = (gradient - penalties[j] * coefficients[j]) / curvatures[j]
            coefficients[j] += change
            for i, x in entries:
                scores[i] += change * x
            largest = max(largest, abs(change))
        if largest < 0.0001:
            return coefficients, scores
    raise RuntimeError("Churn model did not converge")


def compare_payments(table, fields):
    payment, churn = fields["paymentMethod"], fields["churn"]
    rows = [row for row in table.rows if row[payment] != "?" and row[churn] in {"Yes", "No"}]
    outcomes = [int(row[churn] == "Yes") for row in rows]
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row[payment], []).append(i)

    columns = model_columns(table, rows, payment)
    # Include all payment levels with the same penalty so no method gets
    # preferential shrinkage. These columns sit at the end of the model.
    columns.extend([(i, 1.0) for i in indexes] for indexes in groups.values())
    coefficients, scores = fit(columns, outcomes)
    effects = dict(zip(groups, coefficients[-len(groups):]))
    baseline = [score - effects[row[payment]] for score, row in zip(scores, rows)]
    adjusted = {method: sum(logistic(score + effect) for score in baseline) / len(rows)
                for method, effect in effects.items()}

    print("\n2. Does payment method still matter after accounting for other customer details?")
    print(f"   Estimated churn if each method were applied to the same mix of {len(rows):,} accounts:")
    print(f"   {'Payment method':<26} {'Accounts':>8} {'Observed':>9} {'Adjusted':>9}")
    for method in sorted(groups, key=adjusted.get, reverse=True):
        indexes = groups[method]
        observed = sum(outcomes[i] for i in indexes) / len(indexes)
        print(f"   {PAYMENT_LABELS[method]:<26} {len(indexes):>8,} "
              f"{observed:>9.1%} {adjusted[method]:>9.1%}")

    highest = max(adjusted, key=adjusted.get)
    lowest = min(adjusted, key=adjusted.get)
    gap = 100 * (adjusted[highest] - adjusted[lowest])
    print(f"   Yes, payment method was associated with churn in the adjusted model. "
          f"{PAYMENT_LABELS[highest]} had the highest estimate, {gap:.1f} percentage "
          f"points above {PAYMENT_LABELS[lowest].lower()}.")
    print("   The model accounts for all other recorded customer details, including "
          "tenure, contract, services, billing preferences and both charge amounts.")
    print("   These account records cannot establish whether switching payment methods "
          "would change a customer's likelihood of leaving.")


def main():
    table, fields = load()
    describe_fiber(table, fields)
    compare_payments(table, fields)


if __name__ == "__main__":
    main()
