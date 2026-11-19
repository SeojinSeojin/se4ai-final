"""Compare churn within similar service, contract and tenure groups."""

from collections import defaultdict
from statistics import mean

import ezr
from demo_telco_01_remember import SERVICES, tenure_band
from demo_telco_03_remember import DATA
from demo_telco_05_blame import coefficients


def within_groups(groups):
    """Remove each group's average so estimates use only within-group differences."""
    centered = []
    for group in groups:
        averages = [mean(column) for column in zip(*group)]
        centered.extend([value - average for value, average in zip(row, averages)]
                        for row in group)
    return list(map(list, zip(*centered)))


def main():
    source = ezr.csv(DATA)
    names = next(source)
    streaming = ("streamingTV", "streamingMovies")
    other_services = [field for field in SERVICES if field not in streaming]
    fields = (*other_services, "contract", "tenure", *streaming, "MonthlyCharges-", "churn")
    positions = [names.index(field) for field in fields]
    internet = other_services.index("internetService")
    same_bundle, streaming_groups = defaultdict(list), defaultdict(list)
    for row in source:
        *details, tv, movies, bill, churn = (row[at] for at in positions)
        if ("?" in (*details, tv, movies) or not isinstance(bill, (int, float))
                or churn not in ("Yes", "No")):
            continue
        details[-1] = tenure_band(details[-1])
        key = tuple(details)
        left = churn == "Yes"
        same_bundle[key + (tv, movies)].append((bill, left))
        if details[internet] in ("DSL", "Fiber_optic"):
            streaming_groups[key].append((bill, "Yes" in (tv, movies), left))

    comparable_bills = [group for group in same_bundle.values()
                        if len({bill for bill, _ in group}) > 1]
    bills, churn = within_groups(comparable_bills)
    price, = coefficients([bills], churn)
    print("How much does the monthly bill matter for customers with the same services?")
    print(f"  Among {len(bills):,} customers in groups with different bills, paying $10 more "
          f"per month was associated with {abs(1000 * price):.1f} percentage points "
          f"{'higher' if price >= 0 else 'lower'} churn.")
    print("  Each group shares the same phone and internet services, add-ons, contract "
          "type and time-as-a-customer band (0–12, 13–24 or 25+ months).")

    comparable_streaming = [group for group in streaming_groups.values()
                            if len({streams for _, streams, _ in group}) == 2]
    bills, streams, churn = within_groups(comparable_streaming)
    premium, = coefficients([streams], bills)
    overall, = coefficients([streams], churn)
    _, at_same_bill = coefficients([bills, streams], churn)
    print("\nDo streaming add-ons help customers stay?")
    print(f"  Among {len(bills):,} comparable internet customers, those with streaming TV, "
          f"movies or both paid about ${premium:.2f} more a month and had "
          f"{abs(100 * overall):.1f} percentage points {'higher' if overall >= 0 else 'lower'} churn.")
    print(f"  At the same monthly bill, the model estimates {abs(100 * at_same_bill):.1f} "
          f"percentage points {'higher' if at_same_bill >= 0 else 'lower'} churn with streaming.")
    print("  These groups share the same other services, contract type and tenure band. "
          "The same-bill estimate relies on a statistical adjustment because streaming "
          "and higher bills often go together.")
    print("  These comparisons show how billing and streaming line up with churn in "
          "historical records. The impact of changing prices or offering streaming remains unknown.")


if __name__ == "__main__":
    main()
