"""Flag questionable records and find customers whose spending differs from peers."""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import SIGNUP_FIELDS


MATCH_FIELDS = [field for field in SIGNUP_FIELDS if field != "AGE"]
SPEND = "MNTTOTAL"
PEER_COUNT = 15
INCOME_WINDOW = 10_000
INCOME_TAIL = 0.0025


def review_records(customers):
    spending = customers.filter(regex=r"^MNT.*(?<!X)$")
    negative = spending.lt(0)
    income = customers["INCOME"]
    low, high = income[income.gt(0)].quantile([INCOME_TAIL, 1 - INCOME_TAIL])
    unusual_income = income.le(0) | income.lt(low) | income.gt(high)
    flagged = unusual_income | negative.any(axis=1)

    print(f"Records to check before using them for outreach ({flagged.sum():,})")
    print(f"Income review covers nonpositive amounts and the outer {INCOME_TAIL:.2%} "
          f"at each end of positive incomes (below {low:,.0f} or above {high:,.0f}).")
    print("Unusual incomes warrant a source check. Negative regular-product spending "
          "can come from subtracting gold-product spending from the recorded total.")
    for line in customers.index[flagged]:
        reasons = []
        if unusual_income.at[line]:
            reasons.append(f"unusual income {income.at[line]:,.0f}")
        for field in negative.columns[negative.loc[line]]:
            label = "regular-product spending" if field == "MNTREGULARPRODS" else field
            reasons.append(f"negative {label} ({spending.at[line, field]:,.0f})")
        print(f"  Line {line} — " + ", ".join(reasons))
    return flagged


def compare_spending(customers):
    comparisons = []
    complete = customers.dropna(subset=[*MATCH_FIELDS, SPEND])
    for _, family in complete.groupby(MATCH_FIELDS[1:]):
        count = min(PEER_COUNT, len(family) - 1)
        if count < 5:
            continue
        neighbors = NearestNeighbors(n_neighbors=count).fit(family[["INCOME"]])
        # Omitting query rows asks scikit-learn to exclude each row from its peers.
        distances, positions = neighbors.kneighbors()
        nearby = distances <= INCOME_WINDOW
        eligible = nearby.sum(axis=1) >= 5
        if not eligible.any():
            continue
        peer_spending = np.where(nearby, family[SPEND].to_numpy()[positions], np.nan)
        low, median, high = np.nanquantile(peer_spending[eligible], [0.1, 0.5, 0.9], axis=1)
        family = family.loc[eligible]
        comparisons.append(family.assign(
            typical=median, low=low, high=high, gap=family[SPEND] - median
        ))

    print("\nWho spends much more or less than similar households?")
    print(f"We compare recorded total spending with up to {PEER_COUNT} other records "
          "with the same numbers of children and teens at home and the closest incomes "
          f"within {INCOME_WINDOW:,}. Each comparison needs at least five peers.")
    print("Records flagged above are excluded. We show up to five of the largest "
          "gaps in each direction, beyond the middle 80% of peer spending.")
    if not comparisons:
        print("There are too few complete records with comparable households.")
        return

    compared = pd.concat(comparisons)
    for label, ranked in [
        ("Spent more", compared[compared[SPEND].gt(compared.high)].nlargest(5, "gap")),
        ("Spent less", compared[compared[SPEND].lt(compared.low)].nsmallest(5, "gap")),
    ]:
        print(f"\n{label}")
        if ranked.empty:
            print("  No customers met the comparison rule.")
        for line, row in ranked.iterrows():
            print(f"  Line {line} — spent {row[SPEND]:,.0f} vs. a typical peer's "
                  f"{row.typical:,.0f} ({row.gap:+,.0f}). Income {row.INCOME:,.0f}, "
                  f"children at home {row.KIDHOME:.0f}, teens at home {row.TEENHOME:.0f}.")


def main():
    customers = load_customers()
    print("CSV line numbers count the header as line 1.\n")
    flagged = review_records(customers)
    compare_spending(customers.loc[~flagged])


if __name__ == "__main__":
    main()
