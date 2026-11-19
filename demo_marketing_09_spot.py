"""Review questionable marketing records and compare spending with similar households."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PRODUCTS = [
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS",
]
SPENDING = PRODUCTS + ["MNTGOLDPRODS", "MNTTOTAL", "MNTREGULARPRODS"]
FAMILY = ["KIDHOME", "TEENHOME"]
REQUIRED = ["INCOME", *FAMILY, *SPENDING]
INCOME_TAIL = 0.0025
INCOME_WINDOW = 10_000
MIN_PEERS = 12
MAX_PEERS = 30
REPORT_LIMIT = 5


def read_customers():
    data = pd.read_csv(DATA, na_values="?")
    data = data.loc[:, ~data.columns.str.endswith("X")]
    for name in data:
        if name[0].isupper():
            data[name] = pd.to_numeric(data[name], errors="coerce")
    data.index = pd.RangeIndex(2, len(data) + 2, name="CSV row")
    return data


def audit(data):
    positive_income = data.loc[
        np.isfinite(data["INCOME"]) & data["INCOME"].gt(0), "INCOME"
    ]
    low, high = positive_income.quantile([INCOME_TAIL, 1 - INCOME_TAIL])
    print("1. Records to check for possible data errors")
    print(
        f"Income review covers the lowest and highest {INCOME_TAIL:.2%} "
        f"of positive incomes (below {low:,.0f} or above {high:,.0f}). "
        "An unusual income can be genuine."
    )
    flagged = []
    for line, row in data.iterrows():
        reasons = []
        missing = [name for name in REQUIRED if not np.isfinite(row[name])]
        if missing:
            reasons.append("missing or invalid number in " + ", ".join(missing))

        income = row["INCOME"]
        if np.isfinite(income):
            if income <= 0:
                reasons.append(f"nonpositive income ({income:,.0f})")
            elif income < low or income > high:
                reasons.append(f"unusually {'low' if income < low else 'high'} income ({income:,.0f})")

        for name in FAMILY:
            value = row[name]
            if np.isfinite(value) and (value < 0 or value % 1):
                label = "children" if name == "KIDHOME" else "teens"
                reasons.append(f"invalid number of {label} at home ({value:g})")

        for name in SPENDING:
            value = row[name]
            if value >= 0 or not np.isfinite(value):
                continue
            if name == "MNTREGULARPRODS":
                reasons.append(
                    f"negative regular-product amount ({value:,.0f}). "
                    f"The stored total is {row['MNTTOTAL']:,.0f} and gold-product "
                    f"spending is {row['MNTGOLDPRODS']:,.0f}"
                )
            else:
                reasons.append(f"negative spending in {name} ({value:,.0f})")

        total = row[PRODUCTS].sum(min_count=len(PRODUCTS))
        if np.isfinite(total) and np.isfinite(row["MNTTOTAL"]):
            if not np.isclose(total, row["MNTTOTAL"], rtol=0, atol=0.01):
                reasons.append(f"stored total ({row['MNTTOTAL']:,.0f}) differs from product sum ({total:,.0f})")

        if reasons:
            flagged.append(line)
            print(f"  CSV row {line} — " + " | ".join(reasons))
    print(f"{len(flagged):,} of {len(data):,} records flagged for review.")
    print("Check whether the regular-product formula is meant to subtract gold spending from the stored total.")
    return flagged


def compare_spending(data):
    results = []
    for _, group in data.groupby(FAMILY):
        if len(group) <= MIN_PEERS:
            continue

        incomes = group[["INCOME"]].to_numpy()
        amounts = group["MNTTOTAL"].to_numpy()
        # Query without X so scikit-learn leaves the customer out of their own comparison.
        neighbors = NearestNeighbors(n_neighbors=min(MAX_PEERS, len(group) - 1), algorithm="kd_tree")
        neighbors.fit(incomes)
        distances, positions = neighbors.kneighbors()
        for position, (distance, matches) in enumerate(zip(distances, positions)):
            peer_amounts = amounts[matches[distance <= INCOME_WINDOW]]
            if len(peer_amounts) < MIN_PEERS:
                continue
            low, typical, high = np.quantile(peer_amounts, [0.1, 0.5, 0.9])
            actual = amounts[position]
            direction = "more" if actual > high else "less" if actual < low else ""
            results.append((group.index[position], actual - typical, typical, len(peer_amounts), direction))
    return results


def report_spending(data, flagged):
    clean = data.drop(index=flagged)
    unique = clean.drop_duplicates()
    results = compare_spending(unique)
    print("\n2. Customers who spent much more or less than similar households")
    print(
        "Spending is the recorded total for wine, fruit, meat, fish and sweets. "
        "Peers have the same numbers of children and teens at home."
    )
    print(
        f"Each comparison uses {MIN_PEERS} to {MAX_PEERS} other records with the "
        f"closest incomes within {INCOME_WINDOW:,} of the customer's income."
    )
    print(
        f"Omitted {len(flagged):,} flagged records and {len(clean) - len(unique):,} "
        f"exact duplicate copies. Compared {len(results):,} of {len(unique):,} "
        "remaining records with enough peers."
    )
    print(
        f"Showing up to {REPORT_LIMIT} on each side, ranked by the gap from "
        "typical peer spending. To qualify, spending must be above the peer "
        "90th percentile or below the 10th percentile."
    )
    for direction in ("more", "less"):
        matches = [result for result in results if result[-1] == direction]
        matches.sort(key=lambda result: (-abs(result[1]), result[0]))
        print(f"\nSpent {direction} than peers ({len(matches):,} customers qualified)")
        for line, gap, typical, count, _ in matches[:REPORT_LIMIT]:
            row = unique.loc[line]
            print(
                f"  CSV row {line} — income {row['INCOME']:,.0f}, "
                f"children at home {row['KIDHOME']:g}, teens at home {row['TEENHOME']:g}. "
                f"Spent {row['MNTTOTAL']:,.0f} vs. {typical:,.1f} typically among "
                f"{count} peers ({abs(gap):,.1f} {direction})."
            )


def main():
    customers = read_customers()
    print("Marketing customer review")
    print("CSV row numbers count the header as row 1. Amounts use the file's units.\n")
    flagged = audit(customers)
    report_spending(customers, flagged)


if __name__ == "__main__":
    main()
