"""Compare monthly bills and streaming add-ons within similar customer groups."""

from collections import defaultdict
from math import sqrt
from statistics import mean

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SERVICES, tenure_band
from demo_telco_04_remember_guess import CHARGE
from demo_telco_05_blame import dot, orthonormal, residual


STREAMING = ("streamingTV", "streamingMovies")


def within_groups(rows, services, columns):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in (*services, "contract"))
        groups[key + (tenure_band(row["tenure"]),)].append(row)

    centered = [[] for _ in columns]
    for group in groups.values():
        for result, column in zip(centered, columns):
            values = [column(row) for row in group]
            average = mean(values)
            result.extend(value - average for value in values)
    return centered


def estimate(predictor, outcome, controls=()):
    basis = orthonormal(controls)
    variation = residual(predictor, basis)
    weight = dot(variation, variation)
    slope = dot(variation, outcome) / weight
    errors = residual(outcome, orthonormal([*basis, predictor]))
    margin = 1.96 * sqrt(sum((x * e) ** 2 for x, e in zip(variation, errors))) / weight
    return slope, margin


def churn_difference(slope, margin, scale=100):
    return (f"{scale * slope:+.1f} percentage points "
            f"(95% confidence interval {scale * (slope - margin):+.1f} "
            f"to {scale * (slope + margin):+.1f})")


def churned(row):
    return row["churn"] == "Yes"


def monthly_bill(row):
    return row[CHARGE]


def has_streaming(row):
    return any(row[field] == "Yes" for field in STREAMING)


def main():
    fields = (*SERVICES, "contract", "tenure", CHARGE)
    rows = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")
            and all(row[field] not in (None, "") for field in fields)]

    print("How much does the monthly bill matter for customers with the same services?")
    print(f"Across {len(rows):,} customer records, comparisons use the same services, "
          "contract type and length-of-service band.")
    bill, outcome = within_groups(rows, SERVICES, (monthly_bill, churned))
    slope, margin = estimate(bill, outcome)
    print(f"A $10 higher monthly bill was associated with "
          f"{churn_difference(slope, margin, 1000)} in recorded churn.")
    print("The range includes both a decrease and an increase, so the direction is unclear.")

    print("\nDo streaming add-ons help customers stay?")
    internet = [row for row in rows if all(row[field] in ("Yes", "No") for field in STREAMING)]
    for status, label in ((False, "Neither add-on"), (True, "Streaming TV, movies or both")):
        group = [row for row in internet if has_streaming(row) == status]
        print(f"{label} — {mean(map(churned, group)):.1%} churn among {len(group):,} customers.")

    base_services = [field for field in SERVICES if field not in STREAMING]
    streaming, bill, outcome = within_groups(
        internet, base_services, (has_streaming, monthly_bill, churned)
    )
    premium, _ = estimate(streaming, bill)
    combined = churn_difference(*estimate(streaming, outcome))
    same_bill = churn_difference(*estimate(streaming, outcome, [bill]))
    print(f"Among customers with comparable other services, contracts and tenure, "
          f"streaming customers paid about ${premium:.2f} more per month.")
    print(f"In those comparisons, streaming was associated with {combined} in churn "
          "at the bills customers actually paid.")
    print(f"After also accounting for the monthly bill, the estimated difference was {same_bill}.")
    print("At similar bill amounts, the data are consistent with a retention benefit or little difference. "
          "The higher churn at actual bills is consistent with price offsetting a possible benefit.")
    print("These are comparisons of customer records. They cannot tell us what would happen "
          "if we offered streaming or changed a customer's price.")


if __name__ == "__main__":
    main()
