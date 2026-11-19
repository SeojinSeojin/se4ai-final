"""Estimate how monthly bills and streaming add-ons relate to churn."""

from collections import defaultdict
from math import sqrt, sumprod
from pathlib import Path
from statistics import mean, median

import ezr
from demo_telco_03_remember import churn_stats
from demo_telco_05_blame import orthonormal, residual
from demo_telco_06_blame import BILL


STREAMING = ("streamingTV", "streamingMovies")
SERVICES = ("phoneService", "multipleLines", "internetService", "onlineSecurity",
            "onlineBackup", "deviceProtection", "techSupport")
LABELS = ("No streaming", "One add-on", "Both add-ons")


def fit(rows, profiles, controls, terms, outcome):
    """Estimate contrasts within identical service profiles."""
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[tuple(row[name] for name in profiles)].append(index)

    def within(values):
        centered = [0.0] * len(rows)
        for indices in groups.values():
            average = mean(values[index] for index in indices)
            for index in indices:
                centered[index] = values[index] - average
        return centered

    columns = []
    for name in controls:
        values = [row[name] for row in rows]
        if name == "tenure" or name[0].isupper():
            columns.append(within(values))
        else:
            columns.extend(within([value == level for value in values])
                           for level in sorted(set(values))[1:])

    basis = orthonormal(columns)
    y = residual(within(outcome), basis)
    adjusted = [residual(within(term), basis) for term in terms]
    errors = residual(y, orthonormal(adjusted))
    estimates = []
    for index, term in enumerate(adjusted):
        isolated = residual(term, orthonormal(adjusted[:index] + adjusted[index + 1:]))
        information = sumprod(isolated, isolated)
        estimate = sumprod(isolated, y) / information
        margin = 1.96 * sqrt(sum((weight * error) ** 2
                                 for weight, error in zip(isolated, errors))) / information
        estimates.append((estimate, margin))
    return estimates


def percent_points(estimate, margin):
    return (f"{100 * estimate:+.1f} percentage points "
            f"(95% interval {100 * (estimate - margin):+.1f} to "
            f"{100 * (estimate + margin):+.1f})")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    profiles = (*SERVICES, *STREAMING)
    controls = [name for name in names
                if name not in (*profiles, "customerID", "churn", BILL, "TotalCharges-")
                and not name.endswith("X")]
    rows = [dict(zip(names, values)) for values in source]
    rows = [row for row in rows if row["churn"] in ("Yes", "No")
            and all(row[name] not in ("", "?") for name in (*profiles, *controls, BILL))]

    churn = [row["churn"] == "Yes" for row in rows]
    price = [row[BILL] / 5 for row in rows]
    (estimate, margin), = fit(rows, profiles, controls, [price], churn)
    print("1. How much does the monthly bill matter for customers with the same services?")
    print(f"  Estimated change in churn per $5 higher monthly bill — "
          f"{percent_points(estimate, margin)}.")
    print("  The data leave room for either lower or higher churn at a higher price.")
    print(f"  The comparison uses {len(rows):,} customer records and accounts for contract, "
          "time as a customer, billing and payment choices, and demographics.")

    internet = [row for row in rows if row["internetService"] != "No"]
    counts = [sum(row[name] == "Yes" for name in STREAMING) for row in internet]
    indicators = [[count == level for count in counts] for level in (1, 2)]
    churn = [row["churn"] == "Yes" for row in internet]
    bills = [row[BILL] for row in internet]
    with_cost = fit(internet, SERVICES, controls, indicators, churn)
    same_bill = fit(internet, SERVICES, controls, [*indicators, bills], churn)
    premiums = fit(internet, SERVICES, controls, indicators, bills)

    print("\n2. Do streaming add-ons help keep customers, given what they add to the bill?")
    print(f"  Among {len(internet):,} internet customers, these were the observed churn rates:")
    for level, label in enumerate(LABELS):
        group = [row for row, count in zip(internet, counts) if count == level]
        rate, left, total = churn_stats(row["churn"] for row in group)
        print(f"    {label} — {rate:.1%} ({left:,} of {total:,} left), "
              f"median bill ${median(row[BILL] for row in group):.2f}/month")
    print("  Compared with no streaming, after accounting for the other services and "
          "customer differences:")
    for label, (premium, _), total, equal in zip(LABELS[1:], premiums, with_cost, same_bill):
        print(f"    {label} — estimated monthly bill ${premium:.2f} higher.")
        print(f"      Churn difference with the usual bill difference included — "
              f"{percent_points(*total)}.")
        print(f"      Estimated churn difference at the same monthly bill — "
              f"{percent_points(*equal)}.")
    print("  After adjustment, customers with both add-ons were more likely to leave. "
          "The result for one add-on was unclear.")
    print("  The wide ranges for the same-bill comparisons leave the role of the "
          "higher bill uncertain.")
    print("  These are estimates from customer records. They cannot establish what would "
          "happen if you changed prices or offered streaming.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
