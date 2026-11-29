"""Flag questionable records and compare spending with similar households."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
GROCERY_WINE = [
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS",
]
SPENDING = [*GROCERY_WINE, "MNTGOLDPRODS", "MNTTOTAL", "MNTREGULARPRODS"]
FAMILY = ["KIDHOME", "TEENHOME", "PARTNERED"]
PEER_LIMIT = 40
MIN_PEERS = 15
INCOME_FACTOR = 1.30


def read_customers():
    data = pd.read_csv(DATA, na_values="?")
    data = data.loc[:, ~data.columns.str.endswith("X")].copy()
    for name in data:
        if name[0].isupper():
            data[name] = pd.to_numeric(data[name], errors="coerce")
    data.columns = data.columns.str.rstrip("+-")
    # The file has no customer ID. The header is CSV line 1.
    data.index = pd.RangeIndex(2, len(data) + 2)
    return data


def review_records(data):
    print("1. Customer records to check for possible data errors")
    income = data["INCOME"]
    positive = income[income > 0].drop_duplicates()
    q1, q3 = positive.quantile([0.25, 0.75])
    log_q1, log_q3 = np.log([q1, q3])
    low = np.exp(log_q1 - 1.5 * (log_q3 - log_q1))
    high = q3 + 1.5 * (q3 - q1)
    print(f"Income review range from this file: {low:,.0f} to {high:,.0f}. "
          "Unusual incomes can be genuine.")
    subtotal = data[GROCERY_WINE].sum(axis=1, min_count=len(GROCERY_WINE))
    regular = data["MNTTOTAL"] - data["MNTGOLDPRODS"]
    flagged = []
    for line, row in data.iterrows():
        reasons = []
        if pd.notna(row["INCOME"]) and not low <= row["INCOME"] <= high:
            reasons.append(f"income {row['INCOME']:,.0f} outside review range")
        for column in SPENDING:
            if row[column] < 0:
                reason = f"{column} is {row[column]:,.0f}"
                if column == "MNTREGULARPRODS":
                    reason += (f" (recorded total {row['MNTTOTAL']:,.0f} minus "
                               f"gold spending {row['MNTGOLDPRODS']:,.0f})")
                reasons.append(reason)
        if pd.notna(subtotal[line]) and pd.notna(row["MNTTOTAL"]):
            if not np.isclose(subtotal[line], row["MNTTOTAL"]):
                reasons.append("recorded total differs from grocery and wine categories")
        if pd.notna(regular[line]) and pd.notna(row["MNTREGULARPRODS"]):
            if not np.isclose(regular[line], row["MNTREGULARPRODS"]):
                reasons.append("regular-product figure differs from total minus gold spending")
        if reasons:
            flagged.append(line)
            print(f"  CSV line {line}: " + "; ".join(reasons))
    print(f"{len(flagged):,} of {len(data):,} records flagged for source verification.")
    return flagged


def compare_spending(data, flagged):
    print("\n2. Customers spending much more or less than comparable households")
    print("Spending is the recorded grocery and wine total, excluding gold products.")
    print("Peers have the same numbers of children and teens at home and the same "
          "partner status. We use up to 40 other households with the closest incomes "
          "within a factor of 1.30, and require at least 15 peers.")
    print("A standout is outside the middle 80% of peer spending and at least "
          "50% above or one-third below the peer median.")

    eligible = data.drop(index=flagged).dropna(
        subset=["INCOME", "MNTTOTAL", "KIDHOME", "TEENHOME",
                "MARITAL_MARRIED", "MARITAL_TOGETHER"]
    ).copy()
    eligible["PARTNERED"] = eligible[["MARITAL_MARRIED", "MARITAL_TOGETHER"]].eq(1).any(axis=1)
    # Identical records count once in the peer pool. Preserve all CSV line references.
    eligible["record"] = eligible.groupby(list(eligible.columns), dropna=False, sort=False).ngroup()
    lines = eligible.groupby("record", sort=False).apply(lambda group: list(group.index))
    unique = eligible.drop_duplicates("record")
    above, below = [], []
    compared = 0
    for _, group in unique.groupby(FAMILY):
        if len(group) <= MIN_PEERS:
            continue
        incomes = np.log(group[["INCOME"]].to_numpy())
        model = NearestNeighbors(n_neighbors=min(PEER_LIMIT, len(group) - 1)).fit(incomes)
        # Querying the training set without passing X excludes each record itself.
        distances, neighbors = model.kneighbors()
        spending = group["MNTTOTAL"].to_numpy()
        for position, (distance, nearest) in enumerate(zip(distances, neighbors)):
            peers = spending[nearest[distance <= np.log(INCOME_FACTOR)]]
            if len(peers) < MIN_PEERS:
                continue
            compared += 1
            lower, typical, upper = np.quantile(peers, [0.1, 0.5, 0.9])
            actual = spending[position]
            result = actual - typical, group.iloc[position], typical, len(peers)
            if actual > upper and actual >= 1.5 * typical:
                above.append(result)
            elif actual < lower and actual <= typical / 1.5:
                below.append(result)

    print(f"Compared {compared:,} of {len(unique):,} eligible distinct records. "
          f"{len(unique) - compared:,} had too few peers. "
          f"{len(eligible) - len(unique):,} identical copies counted once. "
          f"{len(data) - len(flagged) - len(eligible):,} records lacked comparison fields.")
    for label, results in [("More", above), ("Less", below)]:
        print(f"\n{label} than peers: {len(results):,} standouts "
              "(showing up to 10 with the largest spending gaps)")
        for gap, row, typical, count in sorted(results, key=lambda result: -abs(result[0]))[:10]:
            references = ", ".join(map(str, lines[row["record"]]))
            partner = "partnered" if row["PARTNERED"] else "not partnered"
            print(f"  CSV line(s) {references}: spent {row['MNTTOTAL']:,.0f} vs "
                  f"{typical:,.1f} typical ({gap:+,.1f}, {count} peers). "
                  f"Income {row['INCOME']:,.0f}, children at home {row['KIDHOME']:.0f}, "
                  f"teens at home {row['TEENHOME']:.0f}, {partner}.")
    print("\nThese comparisons describe past spending. Mailing response and retention "
          "would need their own evidence.")


def main():
    data = read_customers()
    flagged = review_records(data)
    compare_spending(data, flagged)


if __name__ == "__main__":
    main()
