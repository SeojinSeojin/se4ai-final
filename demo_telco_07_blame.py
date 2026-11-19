"""Compare churn by monthly bill and streaming among similar telecom accounts."""

from collections import defaultdict
from statistics import mean, median

from demo_marketing_01_remember import load_moot
from demo_telco_01_remember import DATA, SERVICES
from demo_telco_04_remember_guess import BILL, peer_group
from demo_telco_05_blame import OUTCOME

STREAMING = ("streamingTV", "streamingMovies")
BASE_SERVICES = tuple(field for field in SERVICES
                      if field not in (*STREAMING, "internetService"))


def compare(label, groups, split):
    """Give both sides the same mix of groups, favoring groups with overlap."""
    count = weight = left_low = left_high = bill_gap = 0
    for group in groups.values():
        low, high = split(group)
        if not low or not high:
            continue
        size = len(low) + len(high)
        share = len(low) * len(high) / size
        count += size
        weight += share
        left_low += share * mean(row[OUTCOME] == "Yes" for row in low)
        left_high += share * mean(row[OUTCOME] == "Yes" for row in high)
        bill_gap += share * (mean(row[BILL] for row in high) -
                             mean(row[BILL] for row in low))
    if not weight:
        print(f"{label}. No comparison groups contained both options.")
        return
    print(f"{label}. Churn was {left_low / weight:.1%} in the first group and "
          f"{left_high / weight:.1%} in the second "
          f"({100 * (left_high - left_low) / weight:+.1f} percentage points, "
          f"{count:,} comparable accounts). The second group paid "
          f"${abs(bill_gap / weight):.2f} {'more' if bill_gap >= 0 else 'less'} a month on average.")


def split_by_bill(group):
    midpoint = median(row[BILL] for row in group)
    return ([row for row in group if row[BILL] < midpoint],
            [row for row in group if row[BILL] > midpoint])


def split_by_streaming(group):
    return ([row for row in group if all(row[field] == "No" for field in STREAMING)],
            [row for row in group if any(row[field] == "Yes" for field in STREAMING)])


def main():
    by_package, by_base, by_base_and_bill = (defaultdict(list) for _ in range(3))
    for _, row in load_moot(DATA):
        if row.get(OUTCOME) not in ("Yes", "No") or BILL not in row:
            continue
        base = (*peer_group(row), *(row.get(field) for field in BASE_SERVICES))
        streaming = tuple(row.get(field) for field in STREAMING)
        if None in (*base, *streaming):
            continue
        by_package[base + streaming].append(row)
        if all(value in ("Yes", "No") for value in streaming):
            by_base[base].append(row)
            by_base_and_bill[(*base, row[BILL] // 5)].append(row)

    print("Does a higher monthly bill go with more churn for the same services?")
    print("We compare accounts with the same services, contract type and time as a "
          "customer (in bands). We split each group at its middle bill and omit ties.")
    compare("Lower bills versus higher bills", by_package, split_by_bill)

    print("\nDo streaming add-ons help keep customers despite the higher bill?")
    print("We compare internet customers with the same other services, contract type "
          "and tenure band. The second comparison also matches the total monthly bill "
          "in $5 bands.")
    compare("No streaming versus TV, movies or both", by_base, split_by_streaming)
    compare("No streaming versus streaming at a similar monthly bill",
            by_base_and_bill, split_by_streaming)
    print("Streaming customers paid more and left more often in the matched comparison. "
          "The similar-bill check looks for price overlap among those kinds of accounts. "
          "These records cannot tell us how much of the streaming churn gap comes from "
          "the higher bill or whether a streaming offer would improve retention.")


if __name__ == "__main__":
    main()
