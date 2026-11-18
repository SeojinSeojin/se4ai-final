"""Find high-bill retention prospects and estimate churn for an example signup."""

from collections import Counter, defaultdict
from pathlib import Path

import ezr
from demo_marketing_02_guess import closest_customers
from demo_telco_01_remember import readable
from demo_telco_03_remember import report_rate


def main():
    path = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    customer_id, bill, contract, churn = (
        source.names.index(name) for name in
        ("customerID", "MonthlyCharges-", "contract", "churn")
    )
    example, *history = source.rows
    known = [row for row in history if row[churn] in ("Yes", "No")]

    print("Which high-paying customers should we contact first?")
    bills = sorted(row[bill] for row in known if row[bill] != "?")
    cutoff = bills[3 * (len(bills) - 1) // 4]
    print(f"  Start with the top quarter of monthly bills, ${cutoff:,.2f} and up.")
    groups = defaultdict(list)
    for row in known:
        if row[bill] != "?" and row[bill] >= cutoff and row[contract] != "?":
            groups[row[contract]].append(row)

    counts = {name: Counter(row[churn] for row in rows) for name, rows in groups.items()}
    ranked = sorted(counts, key=lambda name: counts[name]["Yes"] / len(groups[name]),
                    reverse=True)
    for name in ranked:
        report_rate(f"{readable(name).capitalize()} contract", counts[name])

    priority = ranked[0]
    prospects = sorted((row for row in groups[priority] if row[churn] == "No"),
                       key=lambda row: (-row[bill], row[customer_id]))
    print(f"  Start with the five highest bills among customers recorded as staying "
          f"in the {readable(priority).lower()} group.")
    for row in prospects[:5]:
        print(f"    {row[customer_id]} — ${row[bill]:,.2f}/month")
    print("  The churn figures describe contract groups in this snapshot.")

    print("\nHow likely is the new customer to leave in the next year?")
    print("  No new profile was supplied, so this example uses the first record's plan "
          "and services and leaves that record out of both comparisons.")
    inputs = {
        "contract", "MonthlyCharges-", "phoneService", "multipleLines",
        "internetService", "onlineSecurity", "onlineBackup", "deviceProtection",
        "techSupport", "streamingTV", "streamingMovies",
    }
    _, _, neighbors = closest_customers(source.names, known, example, inputs, ("churn",))
    print(f"  Example {example[customer_id]} — {readable(example[contract]).lower()} "
          f"contract, ${example[bill]:,.2f}/month.")
    report_rate("Customers with the most similar plans, services, and bills",
                Counter(row[churn] for row in neighbors))
    print("  A next-year probability requires 12 months of follow-up from signup, "
          "which this snapshot lacks.")


if __name__ == "__main__":
    main()
