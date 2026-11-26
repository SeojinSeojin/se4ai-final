"""Describe fiber churn and estimate adjusted payment-method associations."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASE_PAYMENT = "Bank_transfer_(automatic)"
CHURN = "churn"
PAYMENT = "paymentMethod"
SERVICE_ABSENT = {"No_internet_service", "No_phone_service"}


def read_data():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = [name for name in reader.fieldnames
                  if not name.endswith("X") and name != "customerID"]
        rows = []
        for raw in reader:
            row = {}
            for name in fields:
                value = raw[name].strip()
                if value in {"", "?"}:
                    row[name] = None
                elif name[0].isupper():
                    row[name] = float(value)
                else:
                    row[name] = value
            rows.append(row)
    return fields, rows


def readable(value):
    return str(value).replace("_", " ")


def tenure_band(value):
    return ("0–12 months" if value <= 12 else
            "13–24 months" if value <= 24 else
            "25–48 months" if value <= 48 else "49+ months")


def fiber_profile(rows):
    fiber = [row for row in rows if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row[CHURN] == "Yes"]
    stayed = [row for row in fiber if row[CHURN] == "No"]
    labels = {
        "contract": "Contract",
        "tenure": "Time as a customer",
        "onlineSecurity": "Online security",
        "techSupport": "Tech support",
        PAYMENT: "Payment method",
        "paperlessBilling": "Paperless billing",
        "partner": "Has a partner",
        "dependents": "Has dependents",
        "onlineBackup": "Online backup",
        "deviceProtection": "Device protection",
        "streamingTV": "Streams TV",
        "streamingMovies": "Streams movies",
        "multipleLines": "Multiple lines",
        "SeniorCitizen": "Senior citizen",
        "gender": "Gender",
    }
    findings = []
    for field, label in labels.items():
        counts = []
        for group in (left, stayed):
            values = (row[field] for row in group if row[field] is not None)
            if field == "tenure":
                values = map(tenure_band, map(int, values))
            elif field == "SeniorCitizen":
                values = ("Yes" if value else "No" for value in values)
            counts.append(Counter(values))
        churned, retained = counts
        if not churned or not retained:
            continue
        for value, count in churned.items():
            left_share = count / sum(churned.values())
            stayed_share = retained[value] / sum(retained.values())
            if left_share >= 0.40 and left_share > stayed_share:
                findings.append((left_share - stayed_share, label, value,
                                 left_share, stayed_share))

    print("What do fiber customers who leave tend to have in common?")
    print(f"{len(left):,} of {len(left) + len(stayed):,} fiber customers "
          f"with a recorded outcome left ({len(left) / (len(left) + len(stayed)):.1%}).")
    print("The most distinguishing common traits, compared with fiber customers who stayed:")
    shown = set()
    for _, label, value, left_share, stayed_share in sorted(findings, reverse=True):
        if label in shown:
            continue
        shown.add(label)
        print(f"  {label} — {readable(value)}: {left_share:.1%} of those who left "
              f"vs {stayed_share:.1%} of those who stayed")
        if len(shown) == 6:
            break
    print("These traits can overlap and do not establish why customers left.")


def model_data(fields, rows):
    features = [field for field in fields if field != CHURN]
    complete = [row for row in rows if row[CHURN] in {"Yes", "No"}
                and all(row[field] is not None for field in features)]
    # Keep payment indicators together immediately after the intercept.
    features.remove(PAYMENT)
    features.insert(0, PAYMENT)
    columns = [[1.0] * len(complete)]
    for field in features:
        values = [row[field] for row in complete]
        if field[0].isupper():
            center, scale = mean(values), stdev(values)
            if scale:
                scaled = [(value - center) / scale for value in values]
                columns.append(scaled)
                if field != "SeniorCitizen":
                    columns.append([value ** 2 for value in scaled])
            continue

        if field == "tenure":
            # The symbolic labels are month counts in this file. Allow the
            # relationship with churn to change slope at several tenure points.
            years = [int(value) / 12 for value in values]
            columns.append(years)
            columns.extend([max(0.0, year - knot) for year in years]
                           for knot in (0.5, 1, 2, 4))
            continue
        # Internet and phone availability already have their own predictors.
        values = ["No" if value in SERVICE_ABSENT else value for value in values]
        levels = sorted(set(values))
        baseline = BASE_PAYMENT if field == PAYMENT else levels[0]
        indicators = [level for level in levels if level != baseline]
        if field == PAYMENT:
            methods = indicators
        columns.extend([float(value == level) for value in values] for level in indicators)

    return list(zip(*columns)), [row[CHURN] == "Yes" for row in complete], methods


def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1 + exp_value)


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def solve(matrix, rhs):
    """Solve a linear system by elimination with partial pivoting."""
    augmented = [list(row) + [value] for row, value in zip(matrix, rhs)]
    size = len(rhs)
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(augmented[row][col]))
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        lead = augmented[col]
        if abs(lead[col]) < 1e-10:
            raise ValueError("The churn model has redundant or unsupported predictors.")
        for row in augmented[col + 1:]:
            factor = row[col] / lead[col]
            for j in range(col + 1, size + 1):
                row[j] -= factor * lead[j]
    result = [0.0] * size
    for col in reversed(range(size)):
        row = augmented[col]
        result[col] = (row[-1] - dot(row[col + 1:size], result[col + 1:])) / row[col]
    return result


def fit(design, outcomes):
    size = len(design[0])
    coefficients = [0.0] * size
    sparse = [tuple((j, value) for j, value in enumerate(row) if value)
              for row in design]
    for _ in range(50):
        score = [0.0] * size
        information = [[0.0] * size for _ in range(size)]
        for row, active, outcome in zip(design, sparse, outcomes):
            prob = sigmoid(dot(row, coefficients))
            weight = prob * (1 - prob)
            for j, value in active:
                score[j] += value * (outcome - prob)
                weighted = weight * value
                for k, other in active:
                    if k > j:
                        break
                    information[j][k] += weighted * other
        for j in range(size):
            for k in range(j):
                information[k][j] = information[j][k]
        step = solve(information, score)
        if max(map(abs, step)) < 1e-8:
            return coefficients, information
        coefficients = [value + change for value, change in zip(coefficients, step)]
    raise RuntimeError("The churn model did not converge.")


def payment_analysis(fields, rows):
    design, outcomes, methods = model_data(fields, rows)
    coefficients, information = fit(design, outcomes)
    # Hold the observed mix of other traits fixed and vary only payment method.
    first_other = 1 + len(methods)
    scores = [coefficients[0] + dot(row[first_other:], coefficients[first_other:])
              for row in design]
    baseline_rate = mean(map(sigmoid, scores))

    print("\nDoes payment method matter after adjusting for other recorded traits?")
    print(f"Compared customers using a churn model fitted to {len(design):,} complete "
          f"records ({len(rows) - len(design):,} omitted for missing data).")
    print("The model accounts for contract, tenure, services, charges, billing preferences "
          "and the other recorded customer traits.")
    print("Estimated churn for the same mix of customers under each payment method:")
    print(f"  {readable(BASE_PAYMENT)}: {baseline_rate:.1%} (comparison group)")
    clear = []
    for j, method in enumerate(methods, start=1):
        effect = coefficients[j]
        rate = mean(sigmoid(score + effect) for score in scores)
        unit = [float(k == j) for k in range(len(coefficients))]
        margin = 1.96 * math.sqrt(solve(information, unit)[j])
        low, high = math.exp(effect - margin), math.exp(effect + margin)
        print(f"  {readable(method)}: {rate:.1%} "
              f"({100 * (rate - baseline_rate):+.1f} percentage points; "
              f"odds ratio {math.exp(effect):.2f}, 95% CI {low:.2f}–{high:.2f})")
        if abs(effect) > margin:
            clear.append((readable(method), "higher" if effect > 0 else "lower"))
    for method, direction in clear:
        print(f"{method.capitalize()} shows {direction} churn than automatic bank transfer "
              "after adjustment.")
    if not clear:
        print("The model found no clear differences relative to automatic bank transfer.")
    elif len(clear) < len(methods):
        print("The other differences from automatic bank transfer are statistically uncertain.")
    print("These records show an association. Whether switching payment methods would "
          "reduce churn remains unknown.")


def main():
    fields, rows = read_data()
    fiber_profile(rows)
    payment_analysis(fields, rows)


if __name__ == "__main__":
    main()
