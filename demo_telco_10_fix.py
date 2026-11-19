"""Use historical churn comparisons to prioritize two retention offers."""

from collections import defaultdict
from pathlib import Path

import ezr
from demo_telco_07_blame import compare


INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
TENURE = ("0–12 months", "13–24 months", "25–48 months", "49+ months")
MIN_GROUP = 30


def rank_contract_segments(segments, churn):
    ranked, excluded = [], []
    for (service, band), (monthly, annual) in segments.items():
        if min(len(monthly), len(annual)) < MIN_GROUP:
            excluded.append(f"{INTERNET[service]}, {TENURE[band]}")
            continue
        before, after = (sum(row[churn] == "Yes" for row in group) / len(group)
                         for group in (monthly, annual))
        ranked.append((before - after, INTERNET[service], TENURE[band],
                       before, after, len(monthly), len(annual)))
    if not ranked:
        print("Too few records to rank segments.")
        return

    ranked.sort(reverse=True)
    gap, service, tenure, *_ = ranked[0]
    if gap > 0:
        print(f"Start a discount pilot with {service} customers at {tenure} of tenure. "
              f"They had the largest observed gap ({100 * gap:.1f} percentage points).")
    print(f"Segments are ranked by the historical gap, with at least {MIN_GROUP} "
          "customers on each contract type.")
    print(f"{'Internet':<13} {'Tenure':<14} {'Monthly churn (n)':>19} "
          f"{'One-year churn (n)':>19} {'Gap (pp)':>9}")
    for gap, service, tenure, before, after, n_monthly, n_annual in ranked:
        monthly = f"{before:.1%} ({n_monthly:,})"
        annual = f"{after:.1%} ({n_annual:,})"
        print(f"{service:<13} {tenure:<14} {monthly:>19} {annual:>19} {100 * gap:>+9.1f}")

    if excluded:
        print("Too few customers to rank " + "; ".join(excluded) + ".")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    churn, tenure, internet, contract, support, bill = map(names.index, (
        "churn", "tenure", "internetService", "contract", "techSupport", "MonthlyCharges-",
    ))
    support_profiles = defaultdict(list)
    contract_segments = defaultdict(lambda: ([], []))
    for row in source:
        months, service, term = row[tenure], row[internet], row[contract]
        if (row[churn] not in ("Yes", "No") or not isinstance(months, int)
                or months < 0 or service not in INTERNET
                or term not in ("Month_to_month", "One_year")):
            continue
        band = sum(months > cutoff for cutoff in (12, 24, 48))
        contract_segments[service, band][term == "One_year"].append(row)
        if (term == "Month_to_month" and months <= 12 and service != "No"
                and row[support] in ("No", "Yes") and isinstance(row[bill], (int, float))):
            support_profiles[service, months].append(row)

    print("Would free tech support reduce churn in the first year?")
    print("The effect of making support free is unknown. Here is the historical "
          "comparison for first-year month-to-month internet customers, comparing "
          "customers with the same internet type and number of months with us. "
          "Each group is weighted by the size of its smaller side.")
    compare(support_profiles, lambda group: tuple(
        [row for row in group if row[support] == status] for status in ("No", "Yes")
    ), churn, bill, "Without vs with tech support")

    print("\nWhere should we pilot a discount to move customers onto one-year contracts?")
    rank_contract_segments(contract_segments, churn)
    print("The records show existing contracts and add-ons. To measure either offer's "
          "impact, randomly offer it to some eligible customers and compare churn with "
          "those who received no offer over the same follow-up period.")


if __name__ == "__main__":
    main()
