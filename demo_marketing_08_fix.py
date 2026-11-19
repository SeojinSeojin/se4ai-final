"""Find the closest observed comparisons for two marketing groups."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE, SPEND, TENURE
from demo_marketing_05_blame import PROFILE
from demo_marketing_06_justify import FEATURES

DEALS = "NUMDEALSPURCHASES+"
RECENCY = "RECENCY"
PURCHASES = "Total purchases"
BACKGROUND = ["INCOME", "KIDHOME", "TEENHOME", TENURE, RECENCY]
LABELS = {**PROFILE, **FEATURES, PURCHASES: "total purchases"}


def closest_pairs(source, comparison, columns):
    """Match each source customer to the nearest observed comparison customer."""
    profiles = pd.concat([source[columns], comparison[columns]])
    scale = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    scale.fit(profiles)
    neighbors = NearestNeighbors(n_neighbors=1).fit(scale.transform(comparison[columns]))
    distances, positions = neighbors.kneighbors(scale.transform(source[columns]))
    return comparison.iloc[positions[:, 0]], distances[:, 0]


def report(source, comparison, columns, describe):
    if source.empty or comparison.empty:
        print("  There are too few usable records to find a pair.")
        return
    matches, distances = closest_pairs(source, comparison, columns)
    print(f"  Matched each of {len(source):,} shoppers to the closest of "
          f"{len(comparison):,} comparison shoppers. A shopper can be matched more than once.")
    print("  Matched on " + ", ".join(LABELS[col].lower() for col in columns)
          + ", giving each measure equal weight after scaling for its usual spread.")
    position = distances.argmin()
    first, second = source.iloc[position], matches.iloc[position]
    print(f"  Closest pair in the file (CSV lines {first.name} and {second.name}):")
    print(f"    {describe(first)}")
    print(f"    {describe(second)}")
    differences = []
    for col in columns:
        left, right = first[col], second[col]
        label = LABELS[col].capitalize()
        if pd.isna(left) or pd.isna(right):
            differences.append(f"{label} includes a missing value.")
        elif left != right:
            differences.append(f"{label} {left:,.0f} → {right:,.0f}")
    if differences:
        print("  Differences on the matching measures (first shopper → second shopper)")
        for difference in differences:
            print(f"    {difference}")
    else:
        print("  The two shoppers had identical values on every matching measure.")
    return matches


def inactivity_example(row):
    outcome = "accepted the offer" if row[RESPONSE] == 1 else "did not accept the offer"
    return f"{row[RECENCY]:.0f} days since last purchase, {outcome}."


def discount_example(row):
    share = row[DEALS] / row[PURCHASES]
    return f"{row[DEALS]:.0f} of {row[PURCHASES]:.0f} purchases on discount ({share:.1%})."


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2  # Count the header as CSV line 1.
    customers[PURCHASES] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))

    print("How little differs between inactive shoppers and similar shoppers who responded?")
    inactive = customers.loc[customers[RECENCY].gt(60)]
    print("  I used more than 60 days since the last purchase and compared shoppers "
          "who skipped the recorded offer with shoppers who accepted it despite the gap.")
    report(inactive.loc[inactive[RESPONSE].eq(0)],
           inactive.loc[inactive[RESPONSE].eq(1)],
           [*BACKGROUND, *CHANNELS, SPEND], inactivity_example)

    print("\nHow little differs between shoppers who mostly buy on discount and similar full-price shoppers?")
    print("  I counted online, catalog and in-store purchases together. I treated recorded "
          "deal purchases as discounted and the rest as full price. Mostly means more than half.")
    deals, total = customers[DEALS], customers[PURCHASES]
    valid = total.gt(0) & deals.ge(0) & deals.le(total)
    print(f"  Set aside {(~valid).sum():,} records without usable purchase counts and "
          f"{(valid & deals.mul(2).eq(total)).sum():,} with an even split.")
    discounted = customers.loc[valid & deals.mul(2).gt(total)]
    full_price = customers.loc[valid & deals.mul(2).lt(total)]
    matches = report(discounted, full_price, [*BACKGROUND, PURCHASES], discount_example)
    if matches is not None:
        shares = [group[DEALS].div(group[PURCHASES]).median()
                  for group in (discounted, matches)]
        print(f"  Across the matches, the typical discount share was {shares[0]:.1%} "
              f"for discount shoppers and {shares[1]:.1%} for their closest full-price matches.")

    print("\nThese pairs show how similar shoppers behaved in the past. "
          "Whether a change in outreach would change their behavior is unknown.")


if __name__ == "__main__":
    main()
