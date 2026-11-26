"""Estimate churn under two retention offers from historical customer records."""

from collections import Counter, defaultdict
from statistics import mean

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, display
from demo_telco_05_blame import fit, probability
from demo_telco_07_blame import BILL
from demo_telco_09_choose_fix import CATEGORIES

MONTHLY = "Month_to_month"
ANNUAL = "One_year"
MIN_GROUP = 30


def churn_model(rows):
    columns = [[(i, 1.0) for i in range(len(rows))],
               [(i, row["tenure"] / 12) for i, row in enumerate(rows)],
               [(i, row[BILL] / 10) for i, row in enumerate(rows)]]
    index = {}
    for field in CATEGORIES:
        for level in sorted({row[field] for row in rows}):
            index[field, level] = len(columns)
            columns.append([(i, 1.0) for i, row in enumerate(rows) if row[field] == level])
    coefficients, scores = fit(columns, [row["churn"] == "Yes" for row in rows])
    effects = {key: coefficients[j] for key, j in index.items()}
    return scores, effects


def rates(scores, change):
    before = mean(probability(score) for score in scores)
    after = mean(probability(score + change) for score in scores)
    return before - after, before, after


def describe(result):
    drop, before, after = result
    direction = "lower" if drop >= 0 else "higher"
    return (f"{before:.1%} to {after:.1%} estimated churn "
            f"({abs(drop) * 100:.1f} percentage points {direction})")


def contract_segments(rows, scores, change):
    groups = defaultdict(list)
    annual_counts = Counter()
    for row, score in zip(rows, scores):
        segment = (row["internetService"], row["tenure"] <= 12)
        if row["contract"] == MONTHLY:
            groups[segment].append(score)
        elif row["contract"] == ANNUAL:
            annual_counts[segment] += 1

    ranking = []
    for (internet, first_year), group in groups.items():
        if min(len(group), annual_counts[internet, first_year]) >= MIN_GROUP:
            tenure = "first year (0–12 months)" if first_year else "over 12 months"
            ranking.append((rates(group, change), display(internet), tenure, len(group)))
    return sorted(ranking, key=lambda option: option[0][0], reverse=True)


def main():
    rows = [row for _, row in read_moot(DATA) if row["churn"] in ("Yes", "No")
            and all(row[field] is not None for field in (*CATEGORIES, BILL, "tenure"))]
    for row in rows:
        row["tenure"] = int(row["tenure"])
    scores, effects = churn_model(rows)

    eligible = [score for row, score in zip(rows, scores)
                if row["contract"] == MONTHLY and row["tenure"] <= 12
                and row["techSupport"] == "No"]
    support_change = effects["techSupport", "Yes"] - effects["techSupport", "No"]
    print("How much could free tech support reduce first-year churn?")
    support_result = rates(eligible, support_change)
    print(f"Among {len(eligible):,} first-year month-to-month customers who have "
          f"internet and lack tech support, the estimate with free support goes from "
          f"{describe(support_result)}.")
    monthly_first_year = sum(row["contract"] == MONTHLY and row["tenure"] <= 12 for row in rows)
    drop, *_ = support_result
    print(f"Across all {monthly_first_year:,} first-year month-to-month customers, "
          f"that's {abs(100 * drop * len(eligible) / monthly_first_year):.1f} percentage points "
          f"{'lower' if drop >= 0 else 'higher'} if every eligible customer takes it.")

    print("\nWhich customers could benefit most from switching to a one-year contract?")
    contract_change = effects["contract", ANNUAL] - effects["contract", MONTHLY]
    print("Ranked by estimated churn reduction if customers switch. Segments are based on "
          "internet service and tenure, with at least 30 customers on each contract type.")
    for result, internet, tenure, count in contract_segments(rows, scores, contract_change):
        internet_label = "No internet" if internet == "no" else internet
        print(f"  {internet_label}, {tenure} ({count:,} month-to-month customers) | "
              f"{describe(result)}")

    print("First-year fiber customers had too few one-year peers to rank.")

    print("\nEstimates come from historical customer records and account for monthly charges, "
          "tenure, services, billing preferences and demographics. Both comparisons hold "
          "monthly charges fixed. The contract ranking estimates the change among customers "
          "who switch. How many accept a discount and what the discount itself does to churn "
          "would need to be measured in a pilot.")


if __name__ == "__main__":
    main()
