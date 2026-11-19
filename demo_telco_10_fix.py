"""Use historical churn comparisons to prioritize two retention offers."""

from collections import defaultdict
from pathlib import Path

import ezr
from demo_telco_01_remember import label, tenure_band
from demo_telco_08_blame import churn_by, rate


def compare(rows, churn, offer, current, alternative, profile):
    """Weight comparable groups by the mix of customers eligible for the offer."""
    profiles = defaultdict(list)
    for row in rows:
        profiles[profile(row)].append(row)

    eligible = matched = peers = departures = expected = 0
    for group in profiles.values():
        counts = churn_by(group, churn, lambda row: row[offer])
        size = sum(counts[current].values())
        eligible += size
        if size and counts[alternative]:
            matched += size
            peers += sum(counts[alternative].values())
            departures += counts[current]["Yes"]
            expected += size * rate(counts[alternative])
    if matched:
        return departures / matched, expected / matched, matched, eligible, peers


def describe(result):
    before, comparison, matched, eligible, peers = result
    gap = (before - comparison) * 100
    direction = "lower" if gap >= 0 else "higher"
    return (f"{before:.1%} vs. {comparison:.1%} churn "
            f"({abs(gap):.1f} percentage points {direction} in the comparison group; "
            f"{matched:,} of {eligible:,} eligible customers, {peers:,} comparison customers)")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(source))}
    churn, contract, tenure, internet, support = (
        columns[name] for name in ("churn", "contract", "tenure", "internetService", "techSupport")
    )
    monthly, annual = "Month_to_month", "One_year"
    rows = [row for row in source if row[churn] in ("Yes", "No")
            and row[contract] in (monthly, annual) and row[tenure] != "?"
            and row[internet] in ("DSL", "Fiber_optic", "No")]

    print("How much could free tech support reduce first-year churn?")
    first_year = [row for row in rows if row[contract] == monthly
                  and 0 <= row[tenure] <= 12 and row[internet] != "No"
                  and row[support] in ("No", "Yes")]
    result = compare(first_year, churn, support, "No", "Yes",
                     lambda row: (row[internet], row[tenure]))
    if result:
        print("Among month-to-month internet customers in months 0–12, comparing "
              "customers with the same internet type and months of service.")
        print(f"Without vs. with tech support: {describe(result)}.")
    else:
        print("There are too few comparable customers to estimate a historical gap.")
    print("The churn drop from offering tech support for free remains unknown.")

    print("\nWho should get a discount offer to switch to a one-year contract?")
    segments = defaultdict(list)
    for row in rows:
        segments[row[internet], tenure_band(row[tenure])].append(row)

    ranked = []
    for (service, band), group in segments.items():
        result = compare(group, churn, contract, monthly, annual,
                         lambda row: (row[tenure] - 1) // 6)
        if result:
            title = "No internet" if service == "No" else label(service)
            ranked.append((result[0] - result[1], title, band, result))

    if ranked:
        print("Candidates for a trial, ranked by the historical churn gap. We compare "
              "month-to-month with one-year customers with the same internet type "
              "and similar months of service, using six-month groups. We weight the "
              "one-year rates to reflect the mix of month-to-month customers.")
        for _, title, band, result in sorted(ranked, reverse=True):
            print(f"- {title}, {band}: {describe(result)}.")
    else:
        print("There are too few comparable customers to rank segments.")
    print("The largest gaps can be sensitive to small comparison groups. The effect "
          "of a discount to switch remains unknown.")
    print("To measure either offer's impact, randomly offer it to some eligible "
          "customers and compare churn "
          "with customers who receive the usual terms over the same period.")


if __name__ == "__main__":
    main()
