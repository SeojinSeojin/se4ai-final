"""Use historical peer comparisons to prioritize two retention offers."""

from collections import defaultdict

from demo_marketing_01_remember import load_moot
from demo_telco_01_remember import DATA
from demo_telco_04_remember_guess import peer_group
from demo_telco_05_blame import ELECTRONIC, OUTCOME, PAYMENT
from demo_telco_08_blame import SERVICE_NAMES, churn_counts

MONTHLY = "Month_to_month"
ANNUAL = "One_year"
FIRST_YEAR = "0–12 months"


def estimate(groups, field, current, alternative):
    """Weight both churn rates by the current-option customer mix."""
    baseline = comparison = matched = peers = eligible = 0
    for group in groups.values():
        counts = churn_counts(group, field)
        before, after = counts[current], counts[alternative]
        size, peer_count = before.total(), after.total()
        eligible += size
        if min(size, peer_count) < 5:
            continue
        baseline += before["Yes"]
        comparison += size * after["Yes"] / peer_count
        matched += size
        peers += peer_count
    if min(matched, peers) >= 30:
        return baseline / matched, comparison / matched, matched, peers, eligible


def describe(result, alternative):
    before, after, matched, peers, eligible = result
    gap = 100 * (before - after)
    direction = "lower" if gap >= 0 else "higher"
    return (f"Historical churn was {before:.1%} versus {after:.1%} {alternative}, "
            f"{abs(gap):.1f} percentage points {direction}. "
            f"Compared {matched:,} of {eligible:,} eligible records with {peers:,} peers.")


def main():
    support = defaultdict(list)
    contracts = defaultdict(lambda: defaultdict(list))
    for _, row in load_moot(DATA):
        if row.get(OUTCOME) not in ("Yes", "No"):
            continue
        contract, tenure, internet = peer_group(row)
        if contract not in (MONTHLY, ANNUAL) or None in (tenure, internet, row.get(PAYMENT)):
            continue
        payment = row[PAYMENT] == ELECTRONIC
        # Compare first-year customers in narrower tenure bands.
        tenure_detail = (max(1, int(row["tenure"])) - 1) // 3 if tenure == FIRST_YEAR else tenure
        contracts[internet, tenure][tenure_detail, payment].append(row)
        if (contract == MONTHLY and tenure == FIRST_YEAR and internet != "No"
                and row.get("techSupport") in ("No", "Yes")):
            support[internet, tenure_detail, payment].append(row)

    print("1. How much might free tech support reduce first-year churn?")
    print("The offer would go to month-to-month internet customers in their first "
          "12 months who lack tech support. I compared customers with the same "
          "internet service, similar tenure and the same electronic-check status.")
    result = estimate(support, "techSupport", "No", "Yes")
    print(describe(result, "with tech support") if result else
          "Too few comparable accounts to estimate a churn gap.")
    print("This gap is a planning benchmark. The records contain no free-support "
          "trial or follow-up period for measuring the offer's effect.")

    print("\n2. Where should we test a discount for switching to a one-year contract?")
    print("I ranked segments by how much lower historical churn was on one-year "
          "contracts, comparing customers with similar tenure, the same internet "
          "service and the same electronic-check status.")
    ranked = []
    for (internet, tenure), groups in contracts.items():
        result = estimate(groups, "contract", MONTHLY, ANNUAL)
        if result:
            ranked.append((result[0] - result[1], SERVICE_NAMES[internet], tenure, result))

    for _, service, tenure, result in sorted(ranked, reverse=True)[:5]:
        print(f"- {service}, {tenure} — {describe(result, 'on one-year contracts')}")
    if not ranked:
        print("Too few comparable accounts to rank the segments.")
    print("Each comparison uses at least five records per option in each matched "
          "group and at least 30 per option overall. Rates reflect the mix of "
          "matched customers eligible for the offer.")
    print("With a limited budget, test the discount against a no-offer group in "
          "the top segment. Track how many switch, how many stay and what the "
          "discount costs. The historical gap alone cannot tell us those results.")


if __name__ == "__main__":
    main()
