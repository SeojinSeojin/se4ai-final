"""Profile fiber churn and estimate adjusted differences by payment method."""

import csv
from math import sqrt
from statistics import NormalDist, mean, median

from demo_marketing_01_remember import number
from demo_telco_01_remember import DATA, MISSING, label
from demo_telco_03_remember import churn_rates, show_rate
from demo_telco_04_remember_guess import monthly_bill


PAYMENT = "paymentMethod"
REFERENCE = "Bank_transfer_(automatic)"


def fiber_profile(customers):
    fiber = [row for row in customers if row["internetService"] == "Fiber_optic"]
    left, stayed = ([row for row in fiber if row["churn"] == status]
                    for status in ("Yes", "No"))
    print("What do fiber customers who left have in common?")
    show_rate("Fiber customers", (len(left) / len(fiber), len(left), len(fiber)))
    print("Among fiber customers, comparing those who left with those who stayed")
    for field, value, description in (
        ("contract", "Month_to_month", "On a month-to-month contract"),
        ("techSupport", "No", "Without tech support"),
        ("onlineSecurity", "No", "Without online security"),
        (PAYMENT, "Electronic_check", "Paid by electronic check"),
    ):
        shares = [mean(row[field] == value for row in group if row[field] not in MISSING)
                  for group in (left, stayed)]
        print(f"- {description} — {shares[0]:.1%} vs. {shares[1]:.1%}.")
    months = [median(number(row, "tenure") for row in group if row["tenure"] not in MISSING)
              for group in (left, stayed)]
    bills = [median(bill for row in group if (bill := monthly_bill(row)) is not None)
             for group in (left, stayed)]
    print(f"- Median time as a customer — {months[0]:g} vs. {months[1]:g} months.")
    print(f"- Median monthly bill — ${bills[0]:.2f} vs. ${bills[1]:.2f}.")


def design(customers, fields):
    """Encode categorical levels and center and scale numeric predictors."""
    columns = [[1.0] * len(customers)]
    payments = {}
    for field in fields:
        values = [row[field] for row in customers]
        if field[0].isupper():
            nums = list(map(float, values))
            center, span = mean(nums), max(nums) - min(nums)
            if span:
                columns.append([(value - center) / span for value in nums])
            continue

        # Service status already identifies customers in these inapplicable levels.
        values = ["No" if value in {"No_internet_service", "No_phone_service"} else value
                  for value in values]
        levels = sorted(set(values))
        baseline = REFERENCE if field == PAYMENT else levels[0]
        for level in levels:
            if level != baseline:
                if field == PAYMENT:
                    payments[level] = len(columns)
                columns.append([int(value == level) for value in values])
    return columns, payments


def factor(columns):
    """Build the lower Cholesky factor of the design's cross-product matrix."""
    lower = []
    for i, column in enumerate(columns):
        row = []
        for j in range(i + 1):
            cross = sum(a * b for a, b in zip(column, columns[j]))
            if i == j:
                row.append(sqrt(cross - sum(value * value for value in row)))
            else:
                row.append((cross - sum(a * b for a, b in zip(row, lower[j]))) / lower[j][j])
        lower.append(row)
    return lower


def solve(lower, rhs):
    """Solve the cross-product system by forward and backward substitution."""
    forward = []
    for i, row in enumerate(lower):
        forward.append((rhs[i] - sum(a * b for a, b in zip(row, forward))) / row[i])
    result = [0.0] * len(lower)
    for i in reversed(range(len(lower))):
        tail = sum(lower[j][i] * result[j] for j in range(i + 1, len(lower)))
        result[i] = (forward[i] - tail) / lower[i][i]
    return result


def payment_comparison(customers):
    print("\nDoes payment method matter after accounting for other customer details?")
    for method, rate in sorted(churn_rates(customers, PAYMENT).items()):
        show_rate(label(method).capitalize(), rate)

    fields = [field for field in customers[0]
              if field not in {"customerID", "churn"} and not field.endswith("X")]
    complete = [row for row in customers if all(row[field] not in MISSING for field in fields)]
    columns, payments = design(complete, fields)
    outcomes = [int(row["churn"] == "Yes") for row in complete]
    lower = factor(columns)
    coefficients = solve(lower, [sum(x * y for x, y in zip(col, outcomes)) for col in columns])
    rows = list(zip(*columns))
    residuals = [y - sum(x * b for x, b in zip(row, coefficients))
                 for y, row in zip(outcomes, rows)]

    print(f"Adjusted churn differences vs. automatic bank transfer among {len(complete):,} "
          "customers with complete records (percentage points).")
    print("The estimates use a regression with all recorded customer characteristics, "
          "including contract, each tenure month, services, billing and charges.")
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(payments)))
    print("The confidence intervals account for all three comparisons.")
    clear = []
    for method, index in payments.items():
        weights = solve(lower, [int(i == index) for i in range(len(columns))])
        # The contrast's sandwich variance uses one squared contribution per customer.
        error = sqrt(sum((residual * sum(x * w for x, w in zip(row, weights))) ** 2
                         for row, residual in zip(rows, residuals)))
        gap, margin = coefficients[index], critical * error
        print(f"- {label(method).capitalize()} — {100 * gap:+.1f} points "
              f"(95% confidence interval {100 * (gap - margin):+.1f} "
              f"to {100 * (gap + margin):+.1f}).")
        if abs(gap) > margin:
            direction = "higher" if gap > 0 else "lower"
            clear.append(f"{label(method).lower()} was linked to {direction} churn")
    if clear:
        print("After adjustment, " + " and ".join(clear) + " than automatic bank transfer.")
        if len(clear) < len(payments):
            print("The other payment methods showed no clear difference from automatic bank transfer.")
    else:
        print("The adjusted comparisons showed no clear differences from automatic bank transfer.")
    print("These records show associations. Whether switching payment methods reduces churn "
          "would require a test.")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [{field: value.strip() for field, value in row.items()}
                     for row in csv.DictReader(source) if row["churn"].strip() in {"Yes", "No"}]
    fiber_profile(customers)
    payment_comparison(customers)


if __name__ == "__main__":
    main()
