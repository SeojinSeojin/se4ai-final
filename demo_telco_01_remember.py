"""Summarize churn and the customers who stayed in the telco dataset."""

from collections import defaultdict
from pathlib import Path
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


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = ezr.Tbl(ezr.csv(str(path)))
    columns = {col.txt: col.at for col in customers.cols.values()}
    churn, tenure = (columns[name] for name in ("churn", "tenure"))
    known = [row for row in customers.rows if row[churn] in ("Yes", "No")]
    stayed = [row for row in known if row[churn] == "No"]
    traits = {
        "contract": "Contract",
        "paymentMethod": "Payment method",
        "paperlessBilling": "Paperless billing",
        "SeniorCitizen": "Senior citizen",
        "gender": "Gender",
        "partner": "Partner",
        "dependents": "Dependents",
        **SERVICES,
    }

    groups = defaultdict(list)
    for row in known:
        for name, label in traits.items():
            value = row[columns[name]]
            if value != "?":
                if name == "SeniorCitizen":
                    value = "Yes" if value == 1 else "No"
                groups[f"{label} — {str(value).replace('_', ' ')}"].append(row[churn])
        months = row[tenure]
        if months != "?":
            band = "0–12" if months <= 12 else "13–24" if months <= 24 else "25+"
            groups[f"Tenure — {band} months"].append(row[churn])

    print("Which groups had the highest churn in this snapshot?")
    left = len(known) - len(stayed)
    print(f"Overall, {left:,} of {len(known):,} customers left ({left / len(known):.1%}).")
    print("Six highest rates by individual customer characteristic. Groups can overlap.")
    ranked = sorted(groups.items(), key=lambda item: item[1].count("Yes") / len(item[1]),
                    reverse=True)
    for label, outcomes in ranked[:6]:
        left = outcomes.count("Yes")
        print(f"- {label}: {left / len(outcomes):.1%} ({left:,} of {len(outcomes):,} left)")

    print(f"\nWhat does a typical loyal customer look like?")
    print(f"Among the {len(stayed):,} customers who stayed in this snapshot:")
    months = median(row[tenure] for row in stayed if row[tenure] != "?")
    print(f"- Median tenure: {months:g} months")
    loyal = ezr.clone(customers, stayed)
    print("Most common contract and service choices:")
    for name, label in {"contract": "Contract", **SERVICES}.items():
        col = loyal.cols[columns[name]]
        value = ezr.mid(col)
        share = f" ({col.has[value] / col.n:.1%})" if col.n else ""
        print(f"- {label}: {str(value).replace('_', ' ')}{share}")


if __name__ == "__main__":
    main()
