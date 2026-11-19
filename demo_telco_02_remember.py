"""Report the highest monthly bills and churn by household status."""

from collections import defaultdict
from pathlib import Path

import ezr
from demo_telco_01_remember import SERVICES, summarize


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    header = next(source)
    rows = [dict(zip(header, row)) for row in source]

    print("Which customers have the highest monthly bills?")
    bill = "MonthlyCharges-"
    ranked = sorted((row for row in rows if row[bill] != "?"),
                    key=lambda row: row[bill], reverse=True)
    if ranked:
        print(f"Top {min(5, len(ranked))} customers by monthly bill, including any ties:")
        cutoff = ranked[min(5, len(ranked)) - 1][bill]
        for row in ranked:
            if row[bill] < cutoff:
                break
            services = []
            for name, label in SERVICES.items():
                if row[name] == "Yes":
                    services.append(label)
                elif name == "internetService" and row[name] in ("DSL", "Fiber_optic"):
                    services.append(f"{row[name].replace('_', ' ')} internet")
            print(f"  {row['customerID']} — ${row[bill]:,.2f}/month — "
                  f"{', '.join(services) or 'No active services listed'}")
    else:
        print("  No monthly bills are available.")

    print("\nHow does churn differ by partner and dependent status?")
    groups = defaultdict(list)
    for row in rows:
        partner, dependents, churn = row["partner"], row["dependents"], row["churn"]
        if all(value in ("Yes", "No") for value in (partner, dependents, churn)):
            groups[partner, dependents].append(churn)

    for partner in ("No", "Yes"):
        for dependents in ("No", "Yes"):
            label = (f"{'Has a partner' if partner == 'Yes' else 'No partner'}, "
                     f"{'has dependents' if dependents == 'Yes' else 'no dependents'}")
            counts = summarize(groups[partner, dependents])
            if counts.n:
                left = counts.has.get("Yes", 0)
                print(f"  {label} — {left / counts.n:.1%} ({left:,} of {counts.n:,} left)")
            else:
                print(f"  {label} — no customers with known churn status")
    print("These rates describe who left in this customer snapshot.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
