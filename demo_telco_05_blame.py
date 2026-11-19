"""Describe fiber churn and estimate the adjusted payment-method association."""

from collections import Counter
from math import exp, sqrt
from pathlib import Path
from statistics import NormalDist, mean, median, stdev

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTCOME = "churn"
PAYMENT = "paymentMethod"
REFERENCE = "Electronic_check"
LABELS = {
    "contract": "Contract",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "paperlessBilling": "Paperless billing",
    PAYMENT: "Payment method",
}


def label(name, value):
    return f"{LABELS.get(name, name)} = {str(value).replace('_', ' ').lower()}"


def fiber_profile(names, rows):
    fiber = [row for row in rows if row[names.index("internetService")] == "Fiber_optic"]
    left = [row for row in fiber if row[names.index(OUTCOME)] == "Yes"]
    stayed = [row for row in fiber if row[names.index(OUTCOME)] == "No"]
    print("What do fiber customers who left have in common?")
    print(f"{len(left):,} of {len(fiber):,} fiber customers left "
          f"({len(left) / len(fiber):.1%}).")
    traits = []
    for name in LABELS:
        col = names.index(name)
        counts = [Counter(row[col] for row in group if row[col] != "?")
                  for group in (left, stayed)]
        for value, count in counts[0].items():
            among_left = count / counts[0].total()
            among_stayed = counts[1][value] / counts[1].total()
            if among_left >= 0.5 and among_left > among_stayed:
                traits.append((among_left - among_stayed, name, value,
                               among_left, among_stayed))
    print("Most distinctive common traits among the contract, service and billing fields")
    for _, name, value, among_left, among_stayed in sorted(traits, reverse=True)[:5]:
        print(f"  {label(name, value)}: {among_left:.1%} of those who left, "
              f"{among_stayed:.1%} of those who stayed.")
    tenure = names.index("tenure")
    left_tenure, stayed_tenure = (median(row[tenure] for row in group if row[tenure] != "?")
                                  for group in (left, stayed))
    print(f"  Median time as a customer: {left_tenure:g} months for those who left, "
          f"{stayed_tenure:g} months for those who stayed.")


def model_data(names, rows):
    fields = [(i, name) for i, name in enumerate(names)
              if name not in {"customerID", OUTCOME} and not name.endswith("X")]
    outcome = names.index(OUTCOME)
    complete = [row for row in rows if row[outcome] in {"Yes", "No"}
                and all(row[i] not in {"?", ""} for i, _ in fields)]
    # Pool the 11 zero-month records with month one to avoid a tenure level
    # with no churn events, which would have no finite logistic coefficient.
    tenure = names.index("tenure")
    complete = [row[:tenure] + [max(1, row[tenure])] + row[tenure + 1:]
                for row in complete]
    features = []
    payment_terms = {}
    size = 1
    for i, name in fields:
        values = [row[i] for row in complete]
        if name[0].isupper():
            center, scale = mean(values), stdev(values)
            if scale:
                features.append((i, size, center, scale))
                size += 1
        else:
            # The parent service fields already identify these inapplicable levels.
            counts = Counter(value for value in values
                             if value not in {"No_phone_service", "No_internet_service"})
            reference = REFERENCE if name == PAYMENT else counts.most_common(1)[0][0]
            terms = {}
            for value in sorted(counts):
                if value != reference:
                    terms[value] = size
                    size += 1
            features.append((i, terms, None, None))
            if name == PAYMENT:
                payment_terms = terms

    encoded = []
    for row in complete:
        entries = [(0, 1.0)]
        for i, term, center, scale in features:
            if scale is not None:
                entries.append((term, (row[i] - center) / scale))
            elif row[i] in term:
                entries.append((term[row[i]], 1.0))
        encoded.append((entries, row[outcome] == "Yes"))
    return encoded, size, payment_terms


def cholesky(matrix):
    """Factor the lower triangle of a symmetric positive definite matrix."""
    size = len(matrix)
    lower = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            value = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = sqrt(value) if i == j else value / lower[j][j]
    return lower


def forward(lower, rhs):
    result = []
    for i, row in enumerate(lower):
        result.append((rhs[i] - sum(row[j] * v for j, v in enumerate(result))) / row[i])
    return result


def fit_logistic(rows, size):
    coefficients = [0.0] * size
    for _ in range(40):
        score = [0.0] * size
        information = [[0.0] * size for _ in range(size)]
        for entries, left in rows:
            log_odds = sum(coefficients[i] * v for i, v in entries)
            p = 1 / (1 + exp(-log_odds))
            for offset, (i, value) in enumerate(entries):
                score[i] += value * (left - p)
                weight = value * p * (1 - p)
                for j, other in entries[:offset + 1]:
                    information[i][j] += weight * other
        lower = cholesky(information)
        step = forward(lower, score)
        for i in reversed(range(size)):
            step[i] = (step[i] - sum(lower[j][i] * step[j]
                                     for j in range(i + 1, size))) / lower[i][i]
        if max(map(abs, step)) < 1e-5:
            return coefficients, lower
        coefficients = [coef + change for coef, change in zip(coefficients, step)]
    raise RuntimeError("The churn model did not converge")


def payment_analysis(names, rows):
    encoded, size, payment_terms = model_data(names, rows)
    coefficients, lower = fit_logistic(encoded, size)
    print("\nDoes payment method still matter after accounting for other customer details?")
    print(f"The churn model uses {len(encoded):,} customers with complete data "
          f"({len(rows) - len(encoded):,} excluded). It adjusts for every recorded "
          "customer characteristic except the customer ID. It groups the first two "
          "recorded tenure levels (0 and 1 month).")
    print("Compared with electronic check, holding those characteristics fixed")
    critical = NormalDist().inv_cdf(0.975)
    lower_odds = []
    for value, term in payment_terms.items():
        unit = [float(i == term) for i in range(size)]
        se = sqrt(sum(v * v for v in forward(lower, unit)))
        beta = coefficients[term]
        low, high = exp(beta - critical * se), exp(beta + critical * se)
        print(f"  {value.replace('_', ' ').capitalize()}: {exp(beta):.2f} times "
              f"the churn odds (95% confidence interval {low:.2f} to {high:.2f}).")
        if high < 1:
            lower_odds.append(value.replace("_", " ").lower())
    if lower_odds:
        print("Yes, payment method is associated with churn after adjustment. "
              f"Churn odds were lower for {', '.join(lower_odds)} than for electronic check.")
    else:
        print("The estimates do not clearly establish lower odds for any method "
              "compared with electronic check.")
    print("The records alone cannot tell us whether switching payment methods "
          "would make a customer less likely to leave.")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    rows = list(source)
    fiber_profile(names, rows)
    payment_analysis(names, rows)


if __name__ == "__main__":
    main()
