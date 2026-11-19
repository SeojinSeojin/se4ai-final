"""Find the strongest single churn signal and compare internet services."""

from bisect import bisect_left
from collections import defaultdict
from statistics import quantiles

import ezr
from demo_telco_01_remember import GROUP_FIELDS, readable, tenure_band
from demo_telco_03_remember import DATA, churn_summary
from demo_telco_05_blame import coefficients
from demo_telco_07_blame import within_groups


def churn_by_fact(rows, column, churn, numeric=False):
    pairs = [(row[column], row[churn]) for row in rows if row[column] not in ("?", "")]
    cuts = quantiles([value for value, _ in pairs], n=4) if numeric else []
    groups = defaultdict(ezr.Sym)
    overall = ezr.Sym()
    for value, status in pairs:
        group = bisect_left(cuts, value) if numeric else value
        ezr.add(groups[group], status)
        ezr.add(overall, status)
    before = ezr.div(overall)
    after = sum(group.n * ezr.div(group) for group in groups.values()) / overall.n
    return (before - after) / before, groups


def print_rates(groups, labels):
    for value, group in groups.items():
        label = labels[value] if value in labels else readable(str(value))
        print(f"  {label} — {churn_summary(group.has.get('Yes', 0), group.n)}")


def main():
    source = ezr.csv(DATA)
    names = next(source)
    churn, internet, contract, tenure = (
        names.index(name) for name in ("churn", "internetService", "contract", "tenure")
    )
    rows = [row for row in source if row[churn] in ("Yes", "No")]
    labels = {
        **GROUP_FIELDS, "contract": "Contract type", "tenure": "Time as a customer",
        "MonthlyCharges-": "Monthly bill", "TotalCharges-": "Total charges",
        "SeniorCitizen": "Senior status",
    }
    candidates = {
        name: churn_by_fact(rows, at, churn, name[0].isupper() or name == "tenure")
        for at, name in enumerate(names)
        if name not in ("churn", "customerID") and not name.endswith("X")
    }
    best = max(candidates, key=lambda name: candidates[name][0])
    score, groups = candidates[best]
    print("Which single customer fact tells us the most about churn?")
    print(f"  {labels.get(best, best)} was the strongest single clue. Knowing it reduced "
          f"uncertainty about who left by {score:.1%} in these records.")
    print("  Each fact was compared on its own. Numeric facts, including time as a "
          "customer, were grouped into quarters by value.")
    print_rates(groups, {"Month_to_month": "Month-to-month", "One_year": "One-year",
                         "Two_year": "Two-year"})

    print("\nDoes faster internet reduce churn?")
    _, services = candidates["internetService"]
    print("  Fiber customers left more often than DSL customers in these records.")
    print_rates(services, {"Fiber_optic": "Fiber", "No": "No internet service"})
    strata = defaultdict(list)
    for row in rows:
        service = row[internet]
        key = row[contract], tenure_band(row[tenure])
        if service in ("DSL", "Fiber_optic") and "?" not in key:
            strata[key].append((service == "Fiber_optic", row[churn] == "Yes"))

    fiber, left = within_groups(group for group in strata.values()
                                if len({uses_fiber for uses_fiber, _ in group}) == 2)
    gap, = coefficients([fiber], left)
    direction = "higher" if gap >= 0 else "lower"
    print(f"  Among {len(left):,} customers compared within the same contract type and "
          f"tenure band, fiber churn was {100 * abs(gap):.1f} percentage points "
          f"{direction} than DSL churn.")
    print("  The records show service type. Actual speeds and the effect of upgrading "
          "a customer remain unknown.")


if __name__ == "__main__":
    main()
