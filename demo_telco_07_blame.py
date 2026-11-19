"""Compare monthly prices within service bundles and examine streaming churn."""

from collections import defaultdict
from statistics import mean, median

import ezr
from demo_telco_01_remember import DATA, SERVICES, tenure_band
from demo_telco_05_blame import BILL_BANDS, matched_comparison


MONTHLY = "MonthlyCharges-"
STREAMING = ("streamingTV", "streamingMovies")


def compare(groups, outcome, price, label):
    pairs = [(first, second) for first, second in groups if first and second]
    if not pairs:
        print(f"  {label} — no comparable accounts.")
        return
    rates = [(ezr.adds(map(outcome, first), ezr.Sym()),
              ezr.adds(map(outcome, second), ezr.Sym())) for first, second in pairs]
    a, b, p = matched_comparison(rates)
    count = sum(len(first) + len(second) for first, second in pairs)
    weights = [len(first) * len(second) / (len(first) + len(second))
               for first, second in pairs]
    bill_gap = sum(weight * (mean(map(price, first)) - mean(map(price, second)))
                   for weight, (first, second) in zip(weights, pairs)) / sum(weights)
    print(f"  {label} — {a:.1%} vs {b:.1%} left "
          f"({100 * (a - b):+.1f} percentage points, {count:,} accounts).")
    print(f"    Average monthly bill difference in the same comparison "
          f"(first group minus second) was {bill_gap:+.2f} dollars.")
    if p >= 0.05:
        print("    The churn gap could be due to chance.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    column = header.index
    bill, churn, tenure, contract = map(column, (MONTHLY, "churn", "tenure", "contract"))
    base_services = [column(name) for name in SERVICES if name not in STREAMING]
    streaming = [column(name) for name in STREAMING]
    same_bundle = defaultdict(list)
    streaming_groups = defaultdict(lambda: ([], []))
    same_price = defaultdict(lambda: ([], []))
    for row in source:
        if row[churn] not in ("Yes", "No"):
            continue
        if any(row[at] in ("", "?") for at in [bill, tenure, contract, *base_services, *streaming]):
            continue
        profile = (row[contract], tenure_band(row[tenure]), *(row[at] for at in base_services))
        options = tuple(row[at] for at in streaming)
        same_bundle[profile, options].append(row)
        if all(option in ("Yes", "No") for option in options):
            group = 0 if "Yes" in options else 1
            streaming_groups[profile][group].append(row)
            same_price[profile, row[bill] // BILL_BANDS[MONTHLY]][group].append(row)

    def price(row):
        return row[bill]

    def outcome(row):
        return row[churn]

    print("Do customers paying more for the same services leave more often?")
    print("  We compared customers with the same services and contract and similar")
    print("  time as a customer (0–12, 13–24 or 25+ months). Only groups with both")
    print("  options contribute, and groups with more customers on both sides count more.")
    price_pairs = []
    for rows in same_bundle.values():
        typical = median(map(price, rows))
        price_pairs.append(([row for row in rows if price(row) > typical],
                            [row for row in rows if price(row) < typical]))
    compare(price_pairs, outcome, price, "Above vs below each group's median bill")

    print("\nDo streaming add-ons help retain customers, even with a higher bill?")
    print("  Among internet customers, we matched the other services, contract and")
    print("  time as a customer the same way.")
    compare(streaming_groups.values(), outcome, price, "Any streaming vs no streaming")
    compare(same_price.values(), outcome, price,
            f"Any vs no streaming within the same ${BILL_BANDS[MONTHLY]} monthly bill band")
    print("  Streaming customers left more often in the broader comparison. The gap")
    print("  was smaller in the subset with overlapping bills, but streaming customers")
    print("  still paid more there. We cannot tell how much of the gap the bill explains.")
    print("  We used monthly bills because lifetime charges accumulate with tenure.")
    print("  This snapshot cannot tell us whether changing prices or adding streaming")
    print("  would change how many customers leave.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
