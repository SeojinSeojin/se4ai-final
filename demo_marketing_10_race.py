"""Compare three contact lists using held-out campaign responses."""

import csv
import math
import random
from pathlib import Path
from statistics import mean, median, pstdev


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
INCOME = "INCOME"
SPEND = "MNTTOTAL"
PAST_YES = "ACCEPTEDCMPOVERALL"
TENURE = "CUSTOMER_DAYS+"
FEATURES = (
    "RECENCY", SPEND, PAST_YES, TENURE, "KIDHOME", "TEENHOME",
    "MNTWINES", "MNTMEATPRODUCTS", "NUMDEALSPURCHASES+",
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
    "NUMWEBVISITSMONTH+",
)
LOG_FEATURES = {SPEND, "MNTWINES", "MNTMEATPRODUCTS"}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.DictReader(source)
        customers = [
            {
                name: None if value.strip() == "?" else
                float(value) if name[0].isupper() else value
                for name, value in row.items() if not name.endswith("X")
            }
            for row in rows
        ]
    return [row for row in customers if row[RESPONSE] in (0, 1)]


def fit_and_score(train, test):
    """Fit regularized logistic regression using training-fold statistics."""
    scales = []
    for name in FEATURES:
        transform = math.log1p if name in LOG_FEATURES else float
        observed = [transform(row[name]) for row in train if row[name] is not None]
        fill = median(observed) if observed else 0.0
        values = [transform(row[name]) if row[name] is not None else fill for row in train]
        scales.append((name, transform, fill, mean(values), pstdev(values) or 1.0))

    def vector(row):
        return [1.0] + [
            ((transform(row[name]) if row[name] is not None else fill) - center) / spread
            for name, transform, fill, center, spread in scales
        ]

    examples = [(vector(row), row[RESPONSE]) for row in train]
    weights = [0.0] * (len(FEATURES) + 1)

    def score(values):
        return sum(weight * value for weight, value in zip(weights, values))

    for _ in range(250):
        gradient = [0.0] * len(weights)
        for values, response in examples:
            log_odds = max(-35.0, min(35.0, score(values)))
            error = 1.0 / (1.0 + math.exp(-log_odds)) - response
            for index, value in enumerate(values):
                gradient[index] += error * value
        for index in range(len(weights)):
            penalty = 0.02 * weights[index] if index else 0.0
            weights[index] -= 0.5 * (gradient[index] / len(examples) + penalty)

    return [score(vector(row)) for row in test]


def percentiles(rows, name):
    """Give equal values the same midrank. Missing values rank last."""
    order = sorted(
        (index for index, row in enumerate(rows) if row[name] is not None),
        key=lambda index: rows[index][name],
    )
    ranks = [0.0] * len(rows)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and rows[order[end]][name] == rows[order[start]][name]:
            end += 1
        percentile = (start + end + 1) / (2 * len(order))
        for index in order[start:end]:
            ranks[index] = percentile
        start = end
    return ranks


def select(rows, scores, budget):
    # Stable sorting breaks ties using the seeded shuffle, independent of response.
    order = sorted(range(len(rows)), key=scores.__getitem__, reverse=True)
    return [rows[index] for index in order[:budget]]


def compare(advice, baseline, label, budget):
    difference = advice - baseline
    if difference:
        direction = "more" if difference > 0 else "fewer"
        answer = f"{'Yes' if difference > 0 else 'No'}. The response model found {abs(difference)} {direction} responders"
    else:
        answer = "They tied. The response model found the same number of responders"
    print(f"{answer} than {label}." if difference else f"{answer} as {label}.")
    print(f"  Response model: {advice}/{budget} ({advice / budget:.1%}). "
          f"Baseline: {baseline}/{budget} ({baseline / budget:.1%}).")


def main():
    customers = load_customers()
    random.Random(42).shuffle(customers)
    selected = {"Response model": [], "Highest income": [], "Spend and past yeses": []}

    for fold in range(5):
        test = customers[fold::5]
        train = [row for index, row in enumerate(customers) if index % 5 != fold]
        budget = len(test) // 5
        spend_rank = percentiles(test, SPEND)
        yes_rank = percentiles(test, PAST_YES)
        scores = {
            "Response model": fit_and_score(train, test),
            "Highest income": percentiles(test, INCOME),
            "Spend and past yeses": [spend + yes for spend, yes in zip(spend_rank, yes_rank)],
        }
        for name, ranking in scores.items():
            selected[name].extend(select(test, ranking, budget))

    counts = {name: int(sum(row[RESPONSE] for row in rows)) for name, rows in selected.items()}
    budget = len(selected["Response model"])
    advice = counts["Response model"]
    print("Sam's campaign contact test")
    print(f"We replayed the recorded campaign on {len(customers):,} customers in five groups.")
    print(f"Each rule picked about one in five customers per group ({budget} contacts total).")
    print("The model learned from the other four groups before ranking each group.")
    print("We ranked today's rule by giving past spending and past yeses equal weight.")
    print()
    print("Would we do better than contacting our richest customers?")
    compare(advice, counts["Highest income"], "the highest-income list", budget)
    print()
    print("Would we find more responders than today's spend-and-past-yeses rule?")
    compare(advice, counts["Spend and past yeses"], "the spend-and-past-yeses list", budget)
    print()
    print("Past spending and time as a customer among the people each rule picked")
    for name, rows in selected.items():
        spend = mean(row[SPEND] for row in rows if row[SPEND] is not None)
        tenure = mean(row[TENURE] for row in rows if row[TENURE] is not None)
        print(f"  {name:<22} {spend:,.0f} average spend, {tenure:,.0f} average customer days")
    print()
    print("The test measures recorded campaign responses. Future purchases, retention,")
    print("and how many extra responses the outreach itself would cause remain unknown.")


if __name__ == "__main__":
    main()
