"""Benchmark two retention offers using comparable historical accounts."""

from demo_telco_01_remember import DATA, SERVICES, group_value, load_customers
from demo_telco_08_blame import INTERNET, churn_by


MONTH_TO_MONTH = "Month_to_month"
FIRST_YEAR = "0–12 months"


def compare(customers, field, current, alternative, controls):
    """Weight both churn rates to the mix of comparable current accounts."""
    current_left = alternative_left = matched = peers = 0
    total = sum(row[field] == current for row in customers)
    counts = churn_by(
        (row for row in customers if all(row[key] is not None for key in controls)),
        lambda row: (tuple(row[key] for key in controls), row[field]),
    )
    for (profile, value), outcomes in counts.items():
        if value != current:
            continue
        comparison = counts.get((profile, alternative))
        if comparison:
            size, peer_size = sum(outcomes.values()), sum(comparison.values())
            matched += size
            peers += peer_size
            current_left += outcomes["Yes"]
            alternative_left += size * comparison["Yes"] / peer_size
    if matched:
        return current_left / matched, alternative_left / matched, matched, peers, total
    return None


def describe(result, alternative_label):
    current, alternative, matched, peers, total = result
    gap = 100 * (current - alternative)
    direction = "lower" if gap >= 0 else "higher"
    return (f"{current:.1%} vs. {alternative:.1%}, {abs(gap):.1f} percentage points "
            f"{direction} with {alternative_label} "
            f"({matched:,} of {total:,} eligible accounts matched to {peers:,} peers)")


def show_support(customers):
    print("1. Free tech support for first-year month-to-month customers")
    eligible = [row for row in customers if row["contract"] == MONTH_TO_MONTH
                and group_value(row, "tenure") == FIRST_YEAR
                and row["internetService"] in {"DSL", "Fiber_optic"}
                and row["techSupport"] in {"No", "Yes"}]
    controls = (*[field for field in SERVICES if field != "techSupport"], "paymentMethod")
    result = compare(eligible, "techSupport", "No", "Yes", controls)
    if result:
        print(f"  Past churn without vs. with support was {describe(result, 'support')}.")
    else:
        print("  There were too few comparable accounts to measure a churn gap.")
    print("  The offer targets internet customers who lack support. The comparison uses")
    print("  first-year accounts with the same other services and payment method.")
    print("  The actual drop from making support free is unknown. The records show who")
    print("  had support, with no results from a free offer.")


def show_contracts(customers):
    print("\n2. Discount to switch from month-to-month to a one-year contract")
    segments = {}
    for row in customers:
        tenure = group_value(row, "tenure")
        if tenure is not None and row["internetService"] in INTERNET:
            segments.setdefault((tenure, row["internetService"]), []).append(row)

    ranked = []
    for (tenure, service), rows in segments.items():
        result = compare(rows, "contract", MONTH_TO_MONTH, "One_year",
                         ("paymentMethod", "techSupport", "onlineSecurity"))
        if result:
            ranked.append((result[0] - result[1], f"{INTERNET[service]}, {tenure}", result))

    print("  Ranked by the historical churn gap between month-to-month and one-year")
    print("  customers. Within each segment, peers share the same payment method,")
    print("  tech support and online security.")
    for _, label, result in sorted(ranked, reverse=True):
        print(f"  {label} — {describe(result, 'a one-year contract')}.")
    if ranked and max(ranked)[2][3] < 30:
        print("  The top gap rests on fewer than 30 one-year peers. Treat that ranking")
        print("  as tentative when choosing where to spend the pilot budget.")
    if not ranked:
        print("  There were too few comparable accounts to rank segments.")
    print("  These gaps can guide a pilot. The records do not measure how many people")
    print("  would take the discount or how much the offer would reduce churn.")
    print("  With a limited budget, test each offer against a randomly selected group")
    print("  on its current plan and measure departures prevented per dollar spent.")


def main():
    customers = [row for row in load_customers(DATA) if row["churn"] in {"Yes", "No"}]
    show_support(customers)
    show_contracts(customers)


if __name__ == "__main__":
    main()
