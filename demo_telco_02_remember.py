from collections import Counter
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def show_highest_bills(customers, limit=10):
    charge = "MonthlyCharges-"
    ranked = sorted(
        (customer for customer in customers if customer[charge] != "?"),
        key=lambda customer: (-customer[charge], customer["customerID"]),
    )
    print(f"Highest monthly bills (top {limit}, including ties at the cutoff)")
    if not ranked:
        print("No monthly bills were recorded.")
        return

    cutoff = ranked[min(limit, len(ranked)) - 1][charge]
    for customer in ranked:
        if customer[charge] < cutoff:
            break
        phone = {"Yes": "phone with multiple lines", "No": "phone with one line",
                 "No_phone_service": "no phone service"}.get(customer["multipleLines"])
        if customer["phoneService"] == "No":
            phone = "no phone service"
        elif not phone:
            phone = "phone, line count unknown" if customer["phoneService"] == "Yes" else "phone service unknown"
        internet = customer["internetService"]
        internet = {"No": "no internet service", "?": "internet service unknown"}.get(
            internet, internet.replace("_", " ")
        )
        add_ons = [label for field, label in ADD_ONS.items() if customer[field] == "Yes"]
        unknown = [label for field, label in ADD_ONS.items() if customer[field] == "?"]
        services = [phone, internet, *add_ons]
        if unknown:
            services.append(f"unknown status for {', '.join(unknown)}")
        print(f"  {customer['customerID']}  ${customer[charge]:,.2f}/month  |  {', '.join(services)}")


def show_churn(customers):
    outcomes = Counter((c["partner"], c["dependents"], c["churn"]) for c in customers)
    groups = {
        ("No", "No"): "Neither a partner nor dependents",
        ("Yes", "No"): "Partner only",
        ("No", "Yes"): "Dependents only",
        ("Yes", "Yes"): "Both a partner and dependents",
    }
    print("\nObserved churn by partner and dependent status")
    rates = []
    counted = 0
    for (partner, dependents), label in groups.items():
        left = outcomes[partner, dependents, "Yes"]
        total = left + outcomes[partner, dependents, "No"]
        counted += total
        if total:
            rate = 100 * left / total
            rates.append((rate, label))
            print(f"  {label:<33} {rate:5.1f}%  ({left:,} of {total:,} customers left)")
        else:
            print(f"  {label:<33} No recorded outcomes")

    if len(rates) > 1:
        highest, high_group = max(rates)
        lowest, low_group = min(rates)
        print(f"  Highest observed churn was in the '{high_group}' group ({highest:.1f}%).")
        print(f"  The '{low_group}' group had the lowest rate ({lowest:.1f}%), "
              f"a gap of {highest - lowest:.1f} percentage points.")
        print("  These figures describe what happened in the customer records.")
    if counted < len(customers):
        print(f"  {len(customers) - counted:,} records lacked a usable group or churn outcome.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    customers = [dict(zip(table.names, row)) for row in table.rows]
    show_highest_bills(customers)
    show_churn(customers)


if __name__ == "__main__":
    main()
