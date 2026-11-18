"""Use historical churn comparisons to inform two retention offers."""

from collections import Counter, defaultdict
from pathlib import Path

import ezr
from demo_telco_03_remember import report_rate
from demo_telco_07_blame import BILL, SERVICES, STREAMING, churn_gap, comparisons, estimate

MONTHLY = "Month_to_month"
ANNUAL = "One_year"
BUNDLE = SERVICES + STREAMING


def compare(rows, field, option, bundle, same_bill=False):
    """Compare options only within service bundles where both are observed."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in bundle)].append(row)
    matched = [row for group in groups.values()
               if len({row[field] for row in group}) == 2 for row in group]
    if not matched:
        return None
    center, controls, churn, bill = comparisons(matched, bundle)
    if same_bill:
        controls.append(bill)
    result = estimate(center([row[field] == option for row in matched]), churn, controls)
    with_option = sum(row[field] == option for row in matched)
    return result, len(matched) - with_option, with_option


def tech_support(rows):
    print("How much might free tech support cut first-year churn?")
    eligible = [row for row in rows if row["contract"] == MONTHLY
                and 0 <= row["tenure"] <= 12 and row["techSupport"] in ("No", "Yes")
                and row["internetService"] in ("DSL", "Fiber_optic")]
    report_rate("First-year internet customers without tech support",
                Counter(row["churn"] for row in eligible if row["techSupport"] == "No"))
    bundle = tuple(name for name in BUNDLE if name != "techSupport")
    comparison = compare(eligible, "techSupport", "Yes", bundle, same_bill=True)
    if comparison:
        result, without, with_support = comparison
        churn_gap("With tech support versus without", result)
        print(f"  Compared {without:,} without support and {with_support:,} with it, "
              "accounting for other services, months as a customer and the monthly bill.")
        if result[1] <= 0 <= result[2]:
            print("  The data are consistent with churn going down or up.")
    else:
        print("  There are too few comparable customers to estimate a churn gap.")
    print("  The records show who had tech support. The effect of offering it for free "
          "is unknown.")


def contract_discount(rows):
    print("\nWhich customers might benefit most from a one-year contract discount?")
    candidates = [row for row in rows if row["contract"] in (MONTHLY, ANNUAL)]
    ranked = []
    for service, label in (("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")):
        for first_year, period in ((True, "first year"), (False, "after year one")):
            segment = [row for row in candidates if row["internetService"] == service
                       and (row["tenure"] <= 12) == first_year]
            comparison = compare(segment, "contract", ANNUAL, BUNDLE)
            if comparison:
                result, monthly, annual = comparison
                ranked.append((result, f"{label}, {period}", monthly, annual))

    print("  Ranked by how much lower churn was on one-year contracts, comparing "
          "customers with the same services and accounting for months as a customer.")
    for result, label, monthly, annual in sorted(ranked):
        churn_gap(label, result)
        print(f"    Compared {monthly:,} month-to-month and {annual:,} one-year customers.")
    if ranked:
        strongest = [entry for entry in ranked if entry[0][2] < 0]
        if strongest:
            _, label, _, _ = min(strongest)
            print(f"  For a small pilot, start with {label.lower()}. This was the largest "
                  "estimated drop among segments whose ranges stayed below zero. "
                  "Randomly choose who gets the offer so you can measure its effect.")
    else:
        print("  There are too few comparable customers to rank the segments.")
    print("  The records contain no discount offers, so uptake, churn reduction "
          "and savings per dollar are unknown.")


def main():
    path = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    rows = [dict(zip(source.names, row)) for row in source.rows]
    fields = (*BUNDLE, "contract", "tenure", BILL)
    complete = [row for row in rows if row["churn"] in ("Yes", "No")
                and all(row[field] not in ("?", "") for field in fields)]
    tech_support(complete)
    contract_discount(complete)


if __name__ == "__main__":
    main()
