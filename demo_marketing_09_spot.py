"""Review suspect records and compare spending among similar households."""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import load_customers

FAMILY = ["KIDHOME", "TEENHOME"]
SPEND_LABELS = {
    "MNTWINES": "wine", "MNTFRUITS": "fruit", "MNTMEATPRODUCTS": "meat",
    "MNTFISHPRODUCTS": "fish", "MNTSWEETPRODUCTS": "sweets",
    "MNTGOLDPRODS": "gold products", "MNTTOTAL": "total spending",
    "MNTREGULARPRODS": "regular-product spending",
}


def review_records(customers):
    income = customers["INCOME"]
    positive = income[income.gt(0)]
    low, high = np.log(positive).quantile([0.25, 0.75])
    spread = high - low
    lower, upper = np.exp([low - 3 * spread, high + 3 * spread])
    suspect_income = income.le(0) | income.lt(lower) | income.gt(upper)
    negative = customers[list(SPEND_LABELS)].lt(0)
    flagged = suspect_income | negative.any(axis=1)

    print(f"{flagged.sum():,} records to verify before using them for outreach.")
    print(f"Income review range is {lower:,.0f} to {upper:,.0f}, based on the middle "
          "half of reported incomes and treating differences as multiples.")
    for line in customers.index[flagged]:
        row = customers.loc[line]
        reasons = [f"unusual income {row['INCOME']:,.0f}"] if suspect_income.at[line] else []
        reasons.extend(f"negative {SPEND_LABELS[col]} ({row[col]:,.0f})"
                       for col in negative.columns[negative.loc[line]])
        if negative.at[line, "MNTREGULARPRODS"]:
            reasons.append(f"total {row['MNTTOTAL']:,.0f}, gold products "
                           f"{row['MNTGOLDPRODS']:,.0f}")
        print(f"  Line {line:,} — " + ", ".join(reasons))
    print("Check flagged values against the source. For negative regular-product "
          "spending, check how gold products were deducted from the recorded total.")
    return flagged


def compare_spending(customers):
    comparisons = []
    for _, family in customers.groupby(FAMILY):
        if len(family) < 2:
            continue
        income = np.log(family[["INCOME"]])
        search = NearestNeighbors(n_neighbors=min(20, len(family) - 1)).fit(income)
        peers = search.kneighbors(return_distance=False)  # Excludes the customer.
        spending = family["MNTTOTAL"].to_numpy()
        typical = np.median(spending[peers], axis=1)
        comparisons.append(family.assign(typical=typical, gap=spending - typical))

    if not comparisons:
        print("Too few complete records to compare similar households.")
        return

    compared = pd.concat(comparisons)
    print(f"Compared {len(compared):,} customers with up to 20 others who have "
          "the same numbers of kids and teens at home and the closest incomes "
          "in percentage terms.")
    print("Typical spending is the middle value among those peers. The lists show "
          "the largest gaps in spending amounts on each side.")
    for heading, rows in [
        ("Spent much more than peers", compared[compared.gap.gt(0)].nlargest(10, "gap")),
        ("Spent much less than peers", compared[compared.gap.lt(0)].nsmallest(10, "gap")),
    ]:
        print(f"\n{heading}")
        if rows.empty:
            print("  No customers on this side of the comparison.")
        for line, row in rows.iterrows():
            print(f"  Line {line:,} — spent {row['MNTTOTAL']:,.0f} vs. "
                  f"{row.typical:,.1f} typical ({row.gap:+,.1f}). Income "
                  f"{row['INCOME']:,.0f}, kids at home {row['KIDHOME']:.0f}, "
                  f"teens at home {row['TEENHOME']:.0f}.")


def main():
    customers = load_customers()
    print("WHICH CUSTOMER RECORDS MAY CONTAIN ERRORS?")
    flagged = review_records(customers)

    print("\nWHO SPENDS MUCH MORE OR LESS THAN SIMILAR CUSTOMERS?")
    print("The comparison skips flagged records and requires income, household "
          "counts and total spending.")
    complete = customers.loc[~flagged].dropna(subset=["INCOME", *FAMILY, "MNTTOTAL"])
    compare_spending(complete)


if __name__ == "__main__":
    main()
