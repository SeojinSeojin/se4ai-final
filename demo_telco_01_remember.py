"""Describe churn and retained customers in the telco data snapshot."""

from collections import Counter
from statistics import median

import ezr


SERVICES = {
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}
GROUP_FIELDS = {
    "contract": "Contract",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    **SERVICES,
}
MIN_GROUP_SIZE = 100


def customer_rows():
    source = ezr.csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    names = next(source)
    fields = ["tenure", "churn", *GROUP_FIELDS]
    positions = [names.index(field) for field in fields]
    # Tenure is stored in months even though its source header is lowercase.
    yield ["Tenure", *fields[1:]]
    for row in source:
        yield [row[at] for at in positions]


def tenure_band(months):
    if months == "?":
        return months
    if months <= 12:
        return "First 12 months"
    if months <= 24:
        return "13–24 months"
    return "25 months or more"


def readable(value):
    return value.replace("_", " ")


def main():
    customers = ezr.Tbl(customer_rows())
    columns = {name: at for at, name in enumerate(customers.names)}
    churn = columns["churn"]
    rows = [row for row in customers.rows if row[churn] in ("Yes", "No")]
    retained = [row for row in rows if row[churn] == "No"]

    totals, departures = Counter(), Counter()
    for row in rows:
        groups = [("Time as a customer", tenure_band(row[0]))]
        groups.extend((label, row[columns[field]]) for field, label in GROUP_FIELDS.items())
        for group in groups:
            if group[1] != "?":
                totals[group] += 1
                departures[group] += row[churn] == "Yes"

    print("Which groups have the highest churn rates?")
    print(f"In this data snapshot, {len(rows) - len(retained):,} of {len(rows):,} "
          f"customers left ({1 - len(retained) / len(rows):.1%}).")
    print(f"Highest rates among the groups compared, with at least {MIN_GROUP_SIZE} customers. "
          "A customer can appear in more than one group.")
    ranked = sorted(
        (group for group in totals if totals[group] >= MIN_GROUP_SIZE),
        key=lambda group: (-departures[group] / totals[group], -totals[group], group),
    )
    for label, value in ranked[:6]:
        group = label, value
        left, total = departures[group], totals[group]
        print(f"  {label} — {readable(value)}: {left / total:.1%} ({left:,} of {total:,} left)")

    profile = ezr.clone(customers, retained)
    print(f"\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means the customer stayed in this snapshot ({len(retained):,} customers).")
    contract = profile.cols[columns["contract"]]
    common_contract = ezr.mid(contract)
    print(f"  Most common contract: {readable(common_contract)} "
          f"({contract.has[common_contract] / contract.n:.1%}).")
    print(f"  Median time as a customer: {median(row[0] for row in retained if row[0] != '?'):g} months.")
    for field, label in SERVICES.items():
        service = profile.cols[columns[field]]
        if field == "internetService":
            typical = ezr.mid(service)
            print(f"  Most common internet service: {readable(typical)} "
                  f"({service.has[typical] / service.n:.1%}).")
        else:
            print(f"  {label}: {service.has.get('Yes', 0) / service.n:.1%} have it.")


if __name__ == "__main__":
    main()
