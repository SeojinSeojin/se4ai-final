"""Compare historical churn for two proposed retention offers."""

from collections import defaultdict
from pathlib import Path

import ezr
from demo_telco_01_remember import tenure_band
from demo_telco_07_blame import SERVICES, STREAMING, fit, percent_points
from demo_telco_08_blame import INTERNET, MISSING, SERVICE_LABELS, group_churn


MONTHLY = "Month_to_month"
ANNUAL = "One_year"
SUPPORT = "techSupport"
CONTROLS = (*SERVICES, *STREAMING, "SeniorCitizen", "gender", "partner",
            "dependents", "paperlessBilling", "paymentMethod")


def compare(rows, field, current, alternative, minimum):
    profiles = ("tenure", INTERNET)
    controls = tuple(name for name in CONTROLS if name not in (*profiles, field))
    groups = defaultdict(list)
    for row in rows:
        if row[field] in (current, alternative) and all(
            row[name] not in MISSING for name in (*profiles, *controls)
        ):
            groups[tuple(row[name] for name in profiles)].append(row)
    peers = [row for group in groups.values()
             if len({row[field] for row in group}) == 2 for row in group]
    rates = group_churn(peers, lambda row: row[field])
    if any(rates.get(value, (0, 0, 0))[2] < minimum for value in (current, alternative)):
        return None

    # Code the current option as 1 so positive estimates represent lower
    # churn under the alternative.
    (gap, margin), = fit(peers, profiles, controls,
                         [[row[field] == current for row in peers]],
                         [row["churn"] == "Yes" for row in peers])
    return gap, margin, rates


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    records = (dict(zip(names, values)) for values in source)
    rows = [row for row in records
            if row["churn"] in ("Yes", "No") and row["tenure"] not in MISSING]

    print("Free tech support for month-to-month customers in their first year")
    first_year = [row for row in rows if row["contract"] == MONTHLY
                  and 0 <= row["tenure"] < 12 and row[INTERNET] in ("DSL", "Fiber_optic")]
    gap, margin, rates = compare(first_year, SUPPORT, "No", "Yes", minimum=1)
    for value, label in (("No", "Without support"), ("Yes", "With support")):
        rate, left, total = rates[value]
        print(f"  {label}, {rate:.1%} left ({left:,} of {total:,}).")
    print(f"  Estimated reduction associated with having support — {percent_points(gap, margin)}.")
    print("  The range includes zero, so the data leave room for no reduction. "
          "This comparison covers internet subscribers. The records show who had "
          "support, so the effect of giving it away remains unknown.")

    print("\nDiscount to move month-to-month customers onto one-year contracts")
    segments = defaultdict(list)
    for row in rows:
        if row["contract"] in (MONTHLY, ANNUAL):
            segments[tenure_band(row["tenure"])].append(row)
            if row[INTERNET] in SERVICE_LABELS:
                segments[SERVICE_LABELS[row[INTERNET]]].append(row)

    ranked = []
    for label, members in segments.items():
        result = compare(members, "contract", MONTHLY, ANNUAL, minimum=30)
        if result:
            gap, margin, rates = result
            ranked.append((gap, label, margin, rates[MONTHLY][2], rates[ANNUAL][2]))
    print("  Segments ranked by estimated churn reduction with a one-year contract.")
    print("  Time-as-customer and internet groups overlap. Each estimate uses at least "
          "30 records on each contract.")
    for gap, label, margin, monthly, annual in sorted(ranked, reverse=True):
        print(f"    {label} — {percent_points(gap, margin)} "
              f"({monthly:,} month-to-month, {annual:,} one-year).")
    print("  The ranges show uncertainty in the estimates. The records do not show "
          "who would take a discount or how many departures the offer would prevent.")
    print("\nBoth comparisons use customers at the same recorded month of tenure "
          "with the same type of internet service, and account for other recorded "
          "services, customer characteristics and billing choices.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
