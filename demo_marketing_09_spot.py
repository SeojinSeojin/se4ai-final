"""Find records worth checking and customers whose spending stands out."""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import DATA
from demo_marketing_02_guess import SIGNUP_FIELDS

INCOME = "INCOME"
FAMILY = [field for field in SIGNUP_FIELDS if field.endswith("HOME")]
TOTAL = "MNTTOTAL"
SPENDING_NAMES = {
    "MNTWINES": "wine spending",
    "MNTFRUITS": "fruit spending",
    "MNTMEATPRODUCTS": "meat spending",
    "MNTFISHPRODUCTS": "fish spending",
    "MNTSWEETPRODUCTS": "sweets spending",
    "MNTGOLDPRODS": "gold-product spending",
    TOTAL: "total spending",
    "MNTREGULARPRODS": "regular-product spending",
}


def spot_typos(customers):
    income = customers[INCOME]
    low, high = income[income.gt(0)].quantile([0.0025, 0.9975])
    unusual_income = income.le(0) | income.lt(low) | income.gt(high)
    spending = customers[list(SPENDING_NAMES)]
    negative = spending.lt(0)
    flagged = unusual_income | negative.any(axis=1)

    print("Which records should Sam check for possible entry errors?")
    print(f"  {flagged.sum():,} records to check. {negative.any(axis=1).sum():,} have negative spending.")
    print(f"  The lowest and highest quarter-percent of positive incomes "
          f"(below {low:,.0f} or above {high:,.0f}) are worth verifying, "
          "as are any zero or negative incomes. Extreme incomes can be genuine.")
    for index in customers.index[flagged]:
        reasons = [f"unusual income ({income.at[index]:,g})"] if unusual_income.at[index] else []
        reasons.extend(
            f"negative {SPENDING_NAMES[field]} ({spending.at[index, field]:,g})"
            for field in spending.columns[negative.loc[index]]
        )
        print(f"  CSV line {index + 2}: " + "; ".join(reasons))
    return customers.loc[~flagged]


def compare_spending(customers):
    eligible = customers.drop_duplicates().dropna(subset=[INCOME, *FAMILY, TOTAL])
    comparisons = []
    for _, group in eligible.groupby(FAMILY):
        peer_count = min(20, len(group) - 1)
        if peer_count < 5:
            continue
        neighbors = NearestNeighbors(n_neighbors=peer_count).fit(group[[INCOME]])
        # With no query argument, kneighbors excludes each record from its own peers.
        distances, positions = neighbors.kneighbors()
        close = distances <= 0.15 * group[INCOME].to_numpy()[:, None]
        enough = close.sum(axis=1) >= 5
        if not enough.any():
            continue
        positions = positions[enough]
        close = close[enough]
        peer_incomes = group[INCOME].to_numpy()[positions]
        peer_spending = group[TOTAL].to_numpy()[positions]
        typical = np.nanmedian(np.where(close, peer_spending, np.nan), axis=1)
        matched = group.iloc[enough]
        comparisons.append(matched.assign(
            typical=typical, gap=matched[TOTAL] - typical, peers=close.sum(axis=1),
            low_income=np.where(close, peer_incomes, np.inf).min(axis=1),
            high_income=np.where(close, peer_incomes, -np.inf).max(axis=1),
        ))

    print("\nWho spent much more or much less than similar customers?")
    if not comparisons:
        print("  Too few complete, comparable records to estimate typical spending.")
        return
    compared = pd.concat(comparisons)
    print(f"  Compared {len(compared):,} customers. For each one, typical spending is the "
          "median recorded total among up to 20 other customers with the same numbers "
          "of children and teens at home and the closest incomes within 15% of their own. Each comparison "
          "requires at least five peers. It uses complete, distinct records that passed the checks above.")
    for title, examples in [
        ("Spent more than peers", compared.loc[compared.gap.gt(0)].nlargest(5, "gap")),
        ("Spent less than peers", compared.loc[compared.gap.lt(0)].nsmallest(5, "gap")),
    ]:
        print(f"\n  {title} (largest gaps in recorded spending)")
        if examples.empty:
            print("    No examples found.")
        for row in examples.itertuples():
            print(f"    CSV line {row.Index + 2}: spent {row.MNTTOTAL:,.0f} vs. "
                  f"{row.typical:,.1f} typical ({row.gap:+,.1f}) among {row.peers} peers. "
                  f"Income {row.INCOME:,.0f} (peers {row.low_income:,.0f} to {row.high_income:,.0f}). "
                  f"Children at home {row.KIDHOME:g}, teens at home {row.TEENHOME:g}.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    print("CSV line numbers include the header on line 1.\n")
    compare_spending(spot_typos(customers))


if __name__ == "__main__":
    main()
