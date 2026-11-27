"""Compare two retention offers using the existing telco churn model."""

from collections import defaultdict
from statistics import mean

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SERVICES, tenure_group
from demo_telco_05_blame import probability
from demo_telco_07_blame import CONTEXT, fit


DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"No": "Customers without a partner", "Yes": "Customers with a partner"},
    "dependents": {"No": "Customers without dependents", "Yes": "Customers with dependents"},
}


def discount(rows):
    charges = defaultdict(list)
    bundles = [tuple(row[name] for name in SERVICES) for row in rows]
    for row, bundle in zip(rows, bundles):
        charges[bundle].append(row["MonthlyCharges"])
    averages = {bundle: mean(bills) for bundle, bills in charges.items()}
    price = [(row["MonthlyCharges"] - averages[bundle]) / 10
             for row, bundle in zip(rows, bundles)]
    weights, scores = fit(rows, (*SERVICES, *CONTEXT), [price])

    groups = defaultdict(list)
    for row, score in zip(rows, scores):
        cost = 0.10 * row["MonthlyCharges"]
        avoided = probability(score) - probability(score - weights[1] * cost / 10)
        for field, labels in DEMOGRAPHICS.items():
            groups[labels[row[field]]].append((cost, avoided))

    ranked = []
    for label, results in groups.items():
        costs, avoided = map(sum, zip(*results))
        ranked.append((1000 * avoided / costs, label, len(results), costs, avoided))
    ranked.sort(reverse=True)
    best, label, *_ = ranked[0]

    print("Who should get the 10% monthly discount?")
    if best > 0:
        print(f"  Start with {label.lower()}. That group had the largest estimated churn")
        print("  reduction per dollar of discount among the demographics compared.")
    else:
        print("  Hold the discount budget. The model estimates higher churn in every group.")
        print(f"  If a small trial goes ahead, start with {label.lower()},")
        print("  the group with the smallest estimated increase in churn per dollar.")
    print("  The estimate compares bills within the same service bundle and adjusts")
    print("  for contract, tenure, billing setup and demographics.")
    print(f"  {'Demographic':<29} {'Accounts':>8} {'Monthly cost':>13} "
          f"{'Extra exits':>12} {'Per $1,000':>11}")
    for efficiency, label, count, cost, avoided in ranked:
        print(f"  {label:<29} {count:>8,} {f'${cost:,.0f}':>13} "
              f"{-avoided:>+12.1f} {-efficiency:>+11.2f}")
    print("  Groups overlap. Monthly cost assumes every account in that group gets the discount.")


def free_line(rows):
    seniors = [row for row in rows if row["SeniorCitizen"] == 1
               and row["phoneService"] == "Yes" and row["multipleLines"] in ("Yes", "No")]
    multiple = [row["multipleLines"] == "Yes" for row in seniors]
    bills = [(row["MonthlyCharges"] - 70) / 10 for row in seniors]
    services = tuple(name for name in SERVICES if name not in ("phoneService", "multipleLines"))
    weights, scores = fit(seniors, (*services, *CONTEXT), [multiple, bills])
    single_scores = [score for score, has_multiple in zip(scores, multiple) if not has_multiple]
    current = mean(probability(score) for score in single_scores)
    offered = mean(probability(score + weights[1]) for score in single_scores)
    change = 100 * (offered - current)

    print("\nWould a free second phone line help senior citizens stay?")
    print(f"  For the {len(single_scores):,} seniors with one phone line, estimated churn")
    print(f"  goes from {current:.1%} to {offered:.1%} if everyone adds a line at the same bill.")
    print(f"  That's {abs(change):.1f} percentage points {'higher' if change > 0 else 'lower'}.")
    print("  The estimate compares seniors with one line and multiple lines after adjusting")
    print("  for bills, other services, contract, tenure, billing setup and demographics.")


def main():
    required = (*SERVICES, *CONTEXT, "tenure", "MonthlyCharges")
    rows = [dict(row, tenure_band=tenure_group(int(row["tenure"])))
            for row in read_moot(DATA) if row["churn"] in ("Yes", "No")
            and all(row[name] is not None for name in required)]
    discount(rows)
    free_line(rows)
    print("\nThe records show who left and what they paid or subscribed to.")
    print("A randomized offer would measure how many customers each promotion actually retains.")


if __name__ == "__main__":
    main()
