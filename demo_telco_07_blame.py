"""Compare churn by monthly price and streaming among similar telco customers."""

from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import ezr
from demo_telco_03_remember import churn_rates


SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")


def compare(profiles, split, churn, monthly, label, precision=1):
    totals = [0.0] * 4
    weight_total = covered = 0
    for rows in profiles.values():
        low, high = split(rows)
        if not low or not high:
            continue
        weight = min(len(low), len(high))
        weight_total += weight
        covered += len(low) + len(high)
        metrics = [mean(row[churn] == "Yes" for row in side) for side in (low, high)]
        metrics += [mean(row[monthly] for row in side) for side in (low, high)]
        for at, metric in enumerate(metrics):
            totals[at] += weight * metric
    if not weight_total:
        print(f"- {label}. No comparable groups had customers on both sides.")
        return
    low_rate, high_rate, low_bill, high_bill = (x / weight_total for x in totals)
    gap = 100 * (high_rate - low_rate)
    print(f"- {label}. {low_rate:.{precision}%} vs {high_rate:.{precision}%} left "
          f"({gap:+.{precision}f} percentage points), with average monthly bills of "
          f"${low_bill:.2f} vs ${high_bill:.2f}. The comparison covers {covered:,} customers.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = {name: at for at, name in enumerate(next(source))}
    churn, monthly, tenure = (columns[name] for name in ("churn", "MonthlyCharges-", "tenure"))
    service_fields = [columns[name] for name in (*SERVICES, "contract")]
    tv, movies = (columns[name] for name in STREAMING)
    prices, streaming, similar_bills = (defaultdict(list) for _ in range(3))
    internet_customers = []
    for row in source:
        if (row[churn] not in ("Yes", "No")
                or not all(isinstance(row[at], (int, float)) for at in (monthly, tenure))
                or any(row[at] in ("?", "") for at in (*service_fields, tv, movies))):
            continue
        profile = (*[row[at] for at in service_fields], row[tenure] // 12)
        prices[(*profile, row[tv], row[movies])].append(row)
        if row[tv] in ("Yes", "No") and row[movies] in ("Yes", "No"):
            streaming[profile].append(row)
            similar_bills[(*profile, row[monthly] // 5)].append(row)
            internet_customers.append([*row, "Yes" in (row[tv], row[movies])])

    def price_groups(rows):
        center = median(row[monthly] for row in rows)
        return ([row for row in rows if row[monthly] < center],
                [row for row in rows if row[monthly] > center])

    def streaming_groups(rows):
        return ([row for row in rows if row[tv] == row[movies] == "No"],
                [row for row in rows if "Yes" in (row[tv], row[movies])])

    print("Do customers paying more for the same services leave more often?")
    print("We compare customers with the same recorded services, contract type and "
          "tenure band, in 12-month steps. Each group counts in proportion to the "
          "number of customers on its smaller side.")
    compare(prices, price_groups, churn, monthly,
            "Below vs above the group's middle monthly bill (ties omitted)", precision=2)
    print("Churn was virtually the same for the small price differences observed here.")

    print("\nDo streaming add-ons help customers stay, even with a higher bill?")
    print("Across internet customers with complete comparison fields:")
    churn_rates(internet_customers, -1, churn, {False: "No streaming", True: "TV or movies or both"})
    print("We then compare customers with the same other services, contract type "
          "and tenure band, using the same weighting.")
    compare(streaming, streaming_groups, churn, monthly, "No streaming vs any streaming")
    compare(similar_bills, streaming_groups, churn, monthly,
            "No streaming vs any streaming within the same $5 monthly bill band")
    print("Streaming customers left more often once we compared similar plans and tenure. "
          "The lack of comparable customers at similar prices leaves open whether the "
          "higher bill drove that difference. We use the full monthly bill because "
          "cumulative charges also reflect how long someone has been a customer.")


if __name__ == "__main__":
    main()
