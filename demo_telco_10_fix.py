"""Compare churn for retention offers using the historical telco snapshot."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
from math import sqrt
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
MIN_PER_GROUP = 10
TENURE_BANDS = [(0, 3), (4, 6), (7, 12), (13, 24), (25, 48), (49, 72)]
INTERNET_LABELS = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}


@dataclass
class Comparison:
    current: float
    offer: float
    margin: float
    matched: int
    eligible: int
    comparison_customers: int

    @property
    def drop(self):
        return self.current - self.offer


def load_customers():
    source = ezr.csv(str(DATA))
    names = next(source)
    fields = ("tenure", "internetService", "phoneService", "SeniorCitizen",
              "contract", "techSupport", "churn")
    indices = [names.index(field) for field in fields]
    header = ["Tenure", *fields[1:-1], "Churn-"]
    rows = (
        [*(row[index] for index in indices[:-1]),
         {"Yes": 1, "No": 0}.get(row[indices[-1]], "?")]
        for row in source
    )
    table = ezr.Tbl(chain([header], rows))
    return table.rows


def tenure_band(months):
    if isinstance(months, (int, float)):
        for low, high in TENURE_BANDS:
            if low <= months <= high:
                return low, high
    return None


def add_customer(groups, key, arm, churn):
    ezr.add(groups[key][arm], churn)


def new_stratum():
    return ezr.Num("Churn-"), ezr.Num("Churn-")


def rate_variance(group):
    # Half an observation of each outcome keeps all-zero groups from
    # contributing zero sampling uncertainty.
    rate = (ezr.mid(group) * group.n + 0.5) / (group.n + 1)
    return rate * (1 - rate) / group.n


def compare(strata):
    eligible = sum(current.n for current, _ in strata)
    supported = [(current, offer) for current, offer in strata
                 if min(current.n, offer.n) >= MIN_PER_GROUP]
    matched = sum(current.n for current, _ in supported)
    if not matched:
        return None

    current_rate = offer_rate = variance = 0.0
    for current, offer in supported:
        weight = current.n / matched
        current_rate += weight * ezr.mid(current)
        offer_rate += weight * ezr.mid(offer)
        variance += weight ** 2 * (
            rate_variance(current) + rate_variance(offer)
        )
    return Comparison(current_rate, offer_rate, 1.96 * sqrt(variance), matched,
                      eligible, sum(offer.n for _, offer in supported))


def describe(result):
    low = 100 * (result.drop - result.margin)
    high = 100 * (result.drop + result.margin)
    return (
        f"{result.current:.1%} vs. {result.offer:.1%} churn, "
        f"{100 * abs(result.drop):.1f} percentage points "
        f"{'lower' if result.drop >= 0 else 'higher'} "
        f"(approx. 95% sampling interval for the drop {low:+.1f} to {high:+.1f} points). "
        f"Covered {result.matched:,} of {result.eligible:,} eligible customers "
        f"using {result.comparison_customers:,} comparison customers."
    )


def main():
    support = defaultdict(new_stratum)
    contracts = defaultdict(lambda: defaultdict(new_stratum))
    for months, internet, phone, senior, contract, tech, churn in load_customers():
        band = tenure_band(months)
        if band is None or internet not in INTERNET_LABELS or churn == "?":
            continue

        segment = internet, band
        # Unknown matching attributes count toward eligibility only.
        profile = (phone, senior) if "?" not in (phone, senior) else None
        if contract == MONTHLY or (contract == "One_year" and profile is not None):
            add_customer(contracts[segment], profile, int(contract == "One_year"), churn)

        if contract == MONTHLY and 1 <= months <= 12 and internet != "No":
            if tech == "No" or (tech == "Yes" and profile is not None):
                add_customer(support, (segment, profile), int(tech == "Yes"), churn)

    print("1. Free tech support in the first year")
    print("   Eligible customers have month-to-month contracts, internet service, "
          "and 1–12 months of tenure, and currently lack tech support.")
    result = compare(list(support.values()))
    print("   " + (describe(result) if result else "Too few comparable customers to estimate a drop."))

    print("\n2. Discount to switch to a one-year contract")
    ranked = []
    uncovered = []
    for (internet, (low, high)), strata in contracts.items():
        if not any(current.n for current, _ in strata.values()):
            continue
        label = f"{INTERNET_LABELS[internet]}, {low}–{high} months"
        result = compare(list(strata.values()))
        if result:
            ranked.append((label, result))
        else:
            uncovered.append(label)
    if ranked:
        print("   Segments ranked by estimated churn drop among customers who switch.")
        for label, result in sorted(ranked, key=lambda item: item[1].drop, reverse=True):
            print(f"   {label} | {describe(result)}")
        print("   Each estimate assumes the customer switches. "
              "The data does not show how many would accept a discount.")
    if uncovered:
        print("   Too few comparable one-year customers in these segments: "
              + "; ".join(sorted(uncovered)) + ".")

    print("\nHow to read these estimates")
    print("   We compared historical customers in the same internet and tenure groups, "
          "with the same phone-service and senior-citizen status. Each comparison "
          f"needed at least {MIN_PER_GROUP} customers on each side.")
    print("   Customers chose their existing plans and add-ons, so these differences "
          "may reflect who signed up as well as what they signed up for. "
          "The sampling intervals do not account for that bias.")


if __name__ == "__main__":
    main()
