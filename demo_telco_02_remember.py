"""Report the highest monthly bills and churn by household group."""

from collections import defaultdict

import ezr
from demo_telco_01_remember import DATA, SERVICES, label


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {name: at for at, name in enumerate(table.names)}
    bill_at = columns["MonthlyCharges-"]
    id_at = columns["customerID"]
    billed = sorted(
        (row for row in table.rows if row[bill_at] != "?"),
        key=lambda row: (-row[bill_at], row[id_at]),
    )

    print("Which customers have the highest monthly bills?")
    print("Five highest recorded bills, with the services each customer uses:")
    for row in billed[:5]:
        active = []
        for field, title in SERVICES.items():
            value = row[columns[field]]
            if value == "Yes":
                active.append(title)
            elif field == "internetService" and value not in ("No", "?"):
                active.append(f"{label(value)} internet")
        services = ", ".join(active) or "No active services recorded"
        print(f"  {row[id_at]} — ${row[bill_at]:,.2f}/month — {services}")

    print("\nHow does churn differ by partner and dependent status?")
    print("Observed share who left among customers with all three answers recorded:")
    outcomes = defaultdict(ezr.Sym)
    for row in table.rows:
        partner, dependents, churn = (
            row[columns[field]] for field in ("partner", "dependents", "churn")
        )
        if all(value in ("Yes", "No") for value in (partner, dependents, churn)):
            ezr.add(outcomes[partner, dependents], churn)

    for group, title in (
        (("Yes", "Yes"), "Partner and dependents"),
        (("Yes", "No"), "Partner only"),
        (("No", "Yes"), "Dependents only"),
        (("No", "No"), "Neither partner nor dependents"),
    ):
        outcome = outcomes[group]
        if outcome.n:
            left = outcome.has.get("Yes", 0)
            print(f"  {title} — {left / outcome.n:.1%} ({left:,} of {outcome.n:,} left)")
        else:
            print(f"  {title} — no recorded outcomes")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
