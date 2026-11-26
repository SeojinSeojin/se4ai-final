"""Evaluate two retention offers using observed Telco customer records."""

from statistics import mean

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SEGMENTS, SERVICES, display
from demo_telco_05_blame import fit, probability
from demo_telco_07_blame import BILL

DEMOGRAPHICS = ("gender", "SeniorCitizen", "partner", "dependents")
SENIOR = "SeniorCitizen"
LINES = "multipleLines"
DISCOUNT = 0.10
CATEGORIES = (*DEMOGRAPHICS, *SERVICES, "contract", "paymentMethod", "paperlessBilling")


def offer_model(rows):
    """Fit churn odds and return the baseline scores and offer adjustments."""
    columns = [[(i, 1.0) for i in range(len(rows))],
               [(i, row[BILL] / 10) for i, row in enumerate(rows)],
               [(i, float(row["tenure"]) / 12) for i, row in enumerate(rows)]]
    line_columns = {}
    for field in CATEGORIES:
        for level in sorted({row[field] for row in rows}):
            if field == LINES:
                line_columns[level] = len(columns)
            columns.append([(i, 1.0) for i, row in enumerate(rows) if row[field] == level])
    columns.append([(i, 1.0) for i, row in enumerate(rows)
                    if row[SENIOR] == 1 and row[LINES] == "Yes"])
    coefficients, scores = fit(columns, [row["churn"] == "Yes" for row in rows])
    line_change = coefficients[line_columns["Yes"]] - coefficients[line_columns["No"]]
    return scores, coefficients[1] / 10, line_change + coefficients[-1]


def choose_discount(rows, scores, bill_effect):
    print("Who should get the 10% monthly discount?")
    print("With a limited budget, compare expected customers retained per $1,000 in "
          "monthly discounts. Each option uses one demographic trait.")
    options = []
    for field in DEMOGRAPHICS:
        for level in sorted({row[field] for row in rows}):
            group = [(row, score) for row, score in zip(rows, scores) if row[field] == level]
            cost = sum(DISCOUNT * row[BILL] for row, _ in group)
            saves = sum(probability(score) - probability(score - bill_effect * DISCOUNT * row[BILL])
                        for row, score in group)
            options.append((1000 * saves / cost, f"{SEGMENTS[field]} = {display(level)}",
                            len(group), cost, saves))

    for efficiency, label, count, cost, saves in sorted(options, reverse=True):
        print(f"  {label} | {count:,} customers | ${cost:,.0f}/month | "
              f"{saves:+.1f} expected retained | {efficiency:+.2f} per $1,000")
    efficiency, label, *_ = max(options)
    if efficiency > 0:
        print(f"Best group to test first by this measure: {label}.")
    else:
        print("The model projects no retention gain for any demographic.")
        print(f"Hold off on a full rollout. If you test one group, start with "
              f"{label}, the highest-ranked group by this measure.")


def assess_senior_line(rows, scores, line_change):
    senior_scores = [score for row, score in zip(rows, scores)
                     if row[SENIOR] == 1 and row[LINES] == "No"]
    before = mean(probability(score) for score in senior_scores)
    after = mean(probability(score + line_change) for score in senior_scores)
    print("\nWould a free additional phone line reduce senior churn?")
    print(f"For {len(senior_scores):,} seniors with one phone line, estimated churn goes "
          f"from {before:.1%} to {after:.1%} if everyone takes the extra line and their "
          f"bill stays the same ({100 * (after - before):+.1f} percentage points).")
    senior_count = sum(row[SENIOR] == 1 for row in rows)
    overall_change = (after - before) * len(senior_scores) / senior_count
    print(f"Across all {senior_count:,} seniors, that would raise churn by "
          f"{100 * overall_change:.1f} percentage points.")


def main():
    rows = [row for _, row in read_moot(DATA) if row["churn"] in ("Yes", "No")
            and all(row[field] is not None for field in (*CATEGORIES, BILL, "tenure"))]
    scores, bill_effect, line_change = offer_model(rows)
    choose_discount(rows, scores, bill_effect)
    assess_senior_line(rows, scores, line_change)
    print("\nThese estimates compare customers with similar recorded demographics, "
          "tenure, contracts, billing preferences and services. The data has no record "
          "of either offer, so a randomized pilot would measure the actual effect.")


if __name__ == "__main__":
    main()
