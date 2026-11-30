"""Review suspect marketing records and find unusually high and low spenders."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
HOUSEHOLD = ["KIDHOME", "TEENHOME"]
PRODUCTS = [
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS",
]
SPENDING = PRODUCTS + ["MNTGOLDPRODS", "MNTTOTAL", "MNTREGULARPRODS"]
MIN_PEERS = 15
MAX_PEERS = 40


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index = pd.RangeIndex(2, len(customers) + 2, name="CSV row")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
    return customers


def audit(customers):
    income = customers["INCOME"]
    positive = income[income > 0]
    log_q1, log_q3 = np.log(positive).quantile([0.25, 0.75])
    q1, q3 = positive.quantile([0.25, 0.75])
    low = np.exp(log_q1 - 1.5 * (log_q3 - log_q1))
    high = q3 + 1.5 * (q3 - q1)

    print("1. Customer records to check")
    print("Row numbers refer to the original CSV, with the header on row 1.")
    print(f"Review positive incomes below {low:,.0f} or above {high:,.0f}.")
    print("The cutoffs come from this file's middle 50% of incomes, using")
    print("proportional differences at the low end and cash differences at the high end.")
    flagged = []
    for row, customer in customers.iterrows():
        reasons = []
        amount = customer["INCOME"]
        if pd.isna(amount):
            reasons.append("income missing or unreadable")
        elif amount <= 0:
            reasons.append(f"income {amount:,.0f} is zero or negative")
        elif amount < low or amount > high:
            reasons.append(f"income {amount:,.0f} is unusually {'low' if amount < low else 'high'}")

        for name in SPENDING:
            value = customer[name]
            if value < 0:
                if name == "MNTREGULARPRODS":
                    reasons.append(
                        f"regular-products spending {value:,.0f} "
                        f"(recorded total {customer['MNTTOTAL']:,.0f}, "
                        f"gold products {customer['MNTGOLDPRODS']:,.0f})"
                    )
                else:
                    reasons.append(f"{name} shows negative spending ({value:,.0f})")

        total = customer["MNTTOTAL"]
        product_sum = customer[PRODUCTS].sum(min_count=len(PRODUCTS))
        if pd.notna(total) and pd.notna(product_sum) and not np.isclose(total, product_sum):
            reasons.append(f"recorded total {total:,.0f} differs from the five-category sum {product_sum:,.0f}")
        if reasons:
            flagged.append(row)
            print(f"  Row {row} — " + ", ".join(reasons))

    print(f"{len(flagged)} of {len(customers):,} records flagged for review.")
    print("Check unusual incomes against the source. The negative regular-products")
    print("figures can arise when gold-product spending is subtracted from a total")
    print("that already excludes gold products. Check how that field is calculated.")
    return flagged


def compare_spending(customers, flagged):
    eligible = customers.drop(index=flagged).dropna(subset=["INCOME", *HOUSEHOLD, "MNTTOTAL"])
    valid_households = eligible[HOUSEHOLD].ge(0) & eligible[HOUSEHOLD].mod(1).eq(0)
    eligible = eligible.loc[valid_households.all(axis=1)]
    results = []
    compared = 0
    for (kids, teens), group in eligible.groupby(HOUSEHOLD):
        if len(group) <= MIN_PEERS:
            continue
        log_income = np.log(group[["INCOME"]].to_numpy())
        model = NearestNeighbors(n_neighbors=min(MAX_PEERS, len(group) - 1))
        model.fit(log_income)
        distances, peer_indices = model.kneighbors()  # With no query, excludes each row itself.
        totals = group["MNTTOTAL"].to_numpy()
        for position, (distance, indices) in enumerate(zip(distances, peer_indices)):
            peer_totals = totals[indices[distance <= np.log(1.25)]]
            if len(peer_totals) < MIN_PEERS:
                continue
            compared += 1
            p05, q1, median, q3, p95 = np.percentile(peer_totals, [5, 25, 50, 75, 95])
            actual = totals[position]
            gap = actual - median
            if abs(gap) > q3 - q1 and (actual < p05 or actual > p95):
                results.append((gap, group.index[position], kids, teens,
                                group["INCOME"].iloc[position], actual, median, len(peer_totals)))

    print("\n2. Customers who spend much more or less than similar households")
    print("Spending is the recorded total across five food and drink categories, excluding gold products.")
    print("Peers have the same numbers of children and teens. We use up to 40")
    print("closest incomes between 80% and 125% of the customer's own income,")
    print("excluding the customer. We require at least 15 peers.")
    print(f"Compared {compared:,} of {len(customers):,} records "
          f"({len(flagged)} flagged, {len(customers) - len(flagged) - len(eligible)} with incomplete or invalid comparison data, "
          f"{len(eligible) - compared} with too few peers).")
    print("To qualify, spending must fall outside the middle 90% of peer spending")
    print("and differ from the peer median by more than the width of the middle 50%.")
    for label, direction in [("Spent much more", 1), ("Spent much less", -1)]:
        matches = [result for result in results if direction * result[0] > 0]
        matches.sort(key=lambda result: (-abs(result[0]), result[1]))
        print(f"\n{label} — showing {min(8, len(matches))} of {len(matches)} by largest spending gap")
        for gap, row, kids, teens, income, actual, median, count in matches[:8]:
            print(
                f"  Row {row} — income {income:,.0f}, household counts {kids} children / {teens} teens, "
                f"spent {actual:,.0f} vs. {median:,.0f} typical ({gap:+,.0f}, {count} peers)"
            )
        if len(matches) > 8:
            remaining_rows = ", ".join(str(result[1]) for result in matches[8:])
            print(f"  Other matching CSV rows, in order of spending gap: {remaining_rows}")
    print("\nThese comparisons describe past purchases.")


if __name__ == "__main__":
    customers = load_customers()
    compare_spending(customers, audit(customers))
