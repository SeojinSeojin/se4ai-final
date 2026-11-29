"""Flag records for review and compare spending among similar households."""

import pandas as pd
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import load_customers


FAMILY = ["KIDHOME", "TEENHOME"]
SPEND = "MNTTOTAL"
PEERS = 10


def flag_records(customers):
    income = customers["INCOME"]
    low, high = income.quantile([0.0025, 0.9975])
    extreme = income.lt(low) | income.gt(high)
    spending = customers.filter(regex=r"^MNT.*(?<!X)$")
    negative = spending.lt(0)

    print("1. Records to check for possible data-entry errors")
    print(f"Income review uses the lowest and highest 0.25% of reported incomes "
          f"(below {low:,.0f} or above {high:,.0f}). Verify these against the "
          "original records, since extreme incomes can be genuine.")
    print(f"{extreme.sum()} records have extreme incomes. "
          f"{negative.any(axis=1).sum()} records have negative spending.")
    flagged = extreme | negative.any(axis=1)
    for line in customers.index[flagged]:
        reasons = []
        if extreme.loc[line]:
            reasons.append(f"unusually {'low' if income.loc[line] < low else 'high'} "
                           f"income of {income.loc[line]:,.0f}")
        for field in spending.columns[negative.loc[line]]:
            label = {"MNTREGULARPRODS": "regular-product spending",
                     SPEND: "total spending"}.get(field, field)
            reasons.append(f"{label} of {spending.at[line, field]:,.0f}")
        print(f"  CSV line {line} — " + ", ".join(reasons))
    return flagged


def compare_spending(customers, flagged):
    eligible = customers.loc[~flagged].dropna(subset=["INCOME", *FAMILY, SPEND])
    typical = pd.Series(index=eligible.index, dtype=float)
    for _, family in eligible.groupby(FAMILY):
        count = PEERS
        if len(family) <= count:
            continue
        # With no query supplied, sklearn excludes the customer being scored.
        matches = NearestNeighbors(n_neighbors=count).fit(family[["INCOME"]])
        neighbors = matches.kneighbors(return_distance=False)
        typical.loc[family.index] = pd.DataFrame(
            family[SPEND].to_numpy()[neighbors], index=family.index
        ).median(axis=1)

    print("\n2. Who spends much more or less than similar households?")
    print("Spending uses the recorded total across wine, fruit, meat, fish and sweets.")
    print(f"Each customer is compared with {PEERS} other customers with the "
          "same numbers of children and teens at home and the closest incomes. "
          "The comparison uses the middle spending amount among those peers.")
    typical = typical.dropna()
    print(f"Compared {len(typical):,} customers. "
          f"Skipped {len(customers) - len(typical):,} flagged or incomplete records "
          "or customers with fewer than 10 eligible peers.")
    gap = eligible[SPEND].sub(typical).dropna()
    for direction, shortlist in (
        ("more", gap[gap.gt(0)].nlargest(5)),
        ("less", gap[gap.lt(0)].nsmallest(5)),
    ):
        print(f"  Biggest spending gaps for customers who spent {direction}")
        if shortlist.empty:
            print("    No customers in this group.")
        for line, difference in shortlist.items():
            row = eligible.loc[line]
            print(f"    CSV line {line} — spent {row[SPEND]:,.0f}, "
                  f"versus a typical {typical.loc[line]:,.1f} for peers "
                  f"({abs(difference):,.1f} {direction}). Income {row['INCOME']:,.0f}, "
                  f"children at home {row['KIDHOME']:.0f}, teens at home {row['TEENHOME']:.0f}.")


def main():
    customers = load_customers()
    compare_spending(customers, flag_records(customers))


if __name__ == "__main__":
    main()
