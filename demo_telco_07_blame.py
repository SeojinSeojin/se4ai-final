"""Estimate how monthly bills and streaming add-ons are associated with churn."""

from collections import defaultdict
from statistics import mean

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SERVICES, tenure_group
from demo_telco_05_blame import fit_logistic, probability


STREAMING = ("streamingTV", "streamingMovies")
BASE_SERVICES = tuple(name for name in SERVICES if name not in STREAMING)
CONTEXT = ("contract", "paymentMethod", "paperlessBilling", "SeniorCitizen",
           "gender", "partner", "dependents")


def fit(rows, categories, terms):
    """Return coefficients and fitted scores with named terms in leading slots."""
    columns = [[(i, 1.0) for i in range(len(rows))]]
    columns.extend([list(enumerate(values)) for values in terms])
    for name in (*categories, "tenure_band"):
        levels = defaultdict(list)
        for i, row in enumerate(rows):
            levels[row[name]].append((i, 1.0))
        columns.extend(levels[level] for level in sorted(levels)[1:])
    return fit_logistic(columns, [row["churn"] == "Yes" for row in rows])


def price_comparison(rows):
    bills = defaultdict(list)
    for row in rows:
        bundle = tuple(row[name] for name in SERVICES)
        bills[bundle].append(row["MonthlyCharges"])
    typical_bill = {bundle: mean(values) for bundle, values in bills.items()}
    differences = [
        (row["MonthlyCharges"] - typical_bill[tuple(row[name] for name in SERVICES)]) / 10
        for row in rows
    ]
    weights, scores = fit(rows, (*SERVICES, *CONTEXT), [differences])
    gap = mean(probability(score + weights[1]) - probability(score) for score in scores)

    print("How much does the monthly bill matter for customers with the same services?")
    direction = "lower" if gap < 0 else "higher"
    print(f"  Across {len(rows):,} accounts, estimated churn was {abs(gap) * 100:.1f}")
    print(f"  percentage points {direction} on average for a $10 higher monthly bill.")
    print("  The estimate uses bill differences within identical service bundles and")
    print("  accounts for contract, time as a customer, billing setup and demographics.")


def streaming_comparison(rows):
    print("\nDo streaming add-ons help retention, even with a higher bill?")
    print(f"  Among {len(rows):,} internet customers, the table compares the same mix of")
    print("  other services, contracts, time as a customer, billing setup and demographics.")
    counts = [sum(row[name] == "Yes" for name in STREAMING) for row in rows]
    indicators = [[int(count == level) for count in counts] for level in (1, 2)]
    bills = [(row["MonthlyCharges"] - 70) / 10 for row in rows]
    estimates = []
    for terms in (indicators, [*indicators, bills]):
        weights, scores = fit(rows, (*BASE_SERVICES, *CONTEXT), terms)
        effects = (0.0, weights[1], weights[2])
        baseline = [score - effects[count] for score, count in zip(scores, counts)]
        estimates.append([mean(probability(score + effect) for score in baseline)
                          for effect in effects])

    print(f"  {'Streaming add-ons':<20} {'Avg. monthly bill*':>18} "
          f"{'Estimated churn':>16} {'At equal bills':>16}")
    for level, label in enumerate(("None", "One (TV or movies)", "Both TV and movies")):
        bill = mean(row["MonthlyCharges"] for row, count in zip(rows, counts) if count == level)
        bill_label = f"${bill:,.2f}"
        print(f"  {label:<20} {bill_label:>18} {estimates[0][level]:>16.1%} "
              f"{estimates[1][level]:>16.1%}")
    print("  *Observed bill averages. Both churn columns adjust for the customer mix.")
    print("  The equal-bill column also accounts for each customer's monthly charge.")
    print("  Churn was highest with both add-ons, and accounting for the monthly bill")
    print("  barely changed the gap. These records give little support for using")
    print("  streaming add-ons to retain customers.")


def main():
    required = (*SERVICES, *CONTEXT, "tenure", "MonthlyCharges")
    rows = []
    for row in read_moot(DATA):
        if row["churn"] in ("Yes", "No") and all(row[name] is not None for name in required):
            row["tenure_band"] = tenure_group(int(row["tenure"]))
            rows.append(row)
    price_comparison(rows)
    streaming_comparison([row for row in rows if all(row[name] in ("Yes", "No")
                                                    for name in STREAMING)])
    print("\n  These are associations from customer records. A small randomized offer")
    print("  would show whether a discount or streaming promotion actually helps retention.")


if __name__ == "__main__":
    main()
