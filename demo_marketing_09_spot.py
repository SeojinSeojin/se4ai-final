"""Flag questionable entries and find unusually high and low spenders."""

from pathlib import Path

import pandas as pd
from sklearn.neighbors import NearestNeighbors

from demo_marketing_02_guess import PROFILE


INCOME, *FAMILY = PROFILE[1:]
SPEND = "MNTTOTAL"
PEERS = 20
MIN_PEERS = 5
INCOME_WINDOW = 10_000


def flag_records(customers):
    income = customers[INCOME]
    low, high = income.where(income.gt(0)).quantile([0.0025, 0.9975])
    unusual_income = income.le(0) | income.lt(low) | income.gt(high)
    spending_fields = [
        name for name in customers if name.startswith("MNT") and not name.endswith("X")
    ]
    negatives = customers[spending_fields].lt(0)
    flagged = unusual_income | negatives.any(axis=1)

    print("1. Which records should Sam check for possible errors?")
    print(f"Check {flagged.sum():,} of {len(customers):,} records. "
          "CSV line numbers count the header as line 1.")
    print("The income check flags nonpositive values and the outer 0.25% at "
          f"each end of positive incomes (cutoffs {low:,.0f} and {high:,.0f}). "
          "An extreme income may be genuine.")
    for index in customers.index[flagged]:
        reasons = [f"unusual income {income.at[index]:,.0f}"] if unusual_income.at[index] else []
        reasons.extend(
            f"{'regular-product spending' if field == 'MNTREGULARPRODS' else field} "
            f"{customers.at[index, field]:,.0f}"
            for field in negatives.columns[negatives.loc[index]]
        )
        print(f"  Line {index + 2:,} — {', '.join(reasons)}")
    if negatives["MNTREGULARPRODS"].any():
        print("Regular-product spending is recorded as total minus gold-product spending. "
              "Where it is negative, check the underlying amounts and how the field was calculated.")
    return flagged


def peer_baselines(customers):
    typical = pd.Series(index=customers.index, dtype=float)
    counts = pd.Series(0, index=customers.index)
    for _, family in customers.groupby(FAMILY):
        if len(family) <= MIN_PEERS:
            continue
        neighbors = NearestNeighbors(n_neighbors=min(PEERS, len(family) - 1))
        neighbors.fit(family[[INCOME]])
        # With no query X, scikit-learn excludes each customer from their own peers.
        distances, positions = neighbors.kneighbors()
        for index, gaps, peers in zip(family.index, distances, positions):
            nearby = peers[gaps <= INCOME_WINDOW]
            if len(nearby) >= MIN_PEERS:
                typical.at[index] = family[SPEND].iloc[nearby].median()
                counts.at[index] = len(nearby)
    return typical, counts


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?")
    flagged = flag_records(customers)

    print("\n2. Who spends much more or less than similar customers?")
    eligible = customers.loc[~flagged].dropna(subset=[INCOME, *FAMILY, SPEND])
    typical, counts = peer_baselines(eligible)
    differences = (eligible[SPEND] - typical).dropna()
    print(f"Compared {len(differences):,} of {len(customers):,} customers using recorded total spending. "
          "Each comparison uses the median spending of other households with the same "
          f"numbers of children and teens at home and income within {INCOME_WINDOW:,}.")
    print(f"We use the closest {PEERS} by income at most and require at least {MIN_PEERS}. "
          "Flagged records and records missing comparison details are left out.")

    for heading, ranked in [
        ("Biggest spending gaps above peers", differences[differences.gt(0)].nlargest(5)),
        ("Biggest spending gaps below peers", differences[differences.lt(0)].nsmallest(5)),
    ]:
        print(heading)
        if ranked.empty:
            print("  No customers in this group had enough data and a gap in this direction.")
        for index, gap in ranked.items():
            row = eligible.loc[index]
            print(f"  Line {index + 2:,} — spent {row[SPEND]:,.0f} vs. peer median "
                  f"{typical.at[index]:,.1f} ({gap:+,.1f}, {counts.at[index]} peers). "
                  f"Income {row[INCOME]:,.0f}, children {row[FAMILY[0]]:.0f}, "
                  f"teens {row[FAMILY[1]]:.0f}.")


if __name__ == "__main__":
    main()
