"""Find the closest recorded customer examples with a different outcome."""

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, load_customers
from demo_marketing_06_justify import FIELDS


PROFILE = {
    "AGE": "age in years",
    "KIDHOME": "young children at home",
    "TEENHOME": "teenagers at home",
    "CUSTOMER_DAYS": FIELDS["CUSTOMER_DAYS"],
    "PURCHASES": FIELDS["PURCHASES"],
}


def compare_neighbors(target, reference, fields, describe_outcome):
    columns = list(fields)
    target = target.dropna(subset=columns)
    reference = reference.dropna(subset=columns)
    if target.empty or reference.empty:
        print("  There are too few complete customer records to make this comparison.")
        return

    scale = StandardScaler().fit(reference[columns])
    neighbors = NearestNeighbors(n_neighbors=1, metric="manhattan")
    neighbors.fit(scale.transform(reference[columns]))
    distances, indices = neighbors.kneighbors(scale.transform(target[columns]))
    matches = reference.iloc[indices.ravel()]
    closest = distances.argmin()
    left, right = target.iloc[closest], matches.iloc[closest]

    print(f"  Matched {len(target):,} customers against {len(reference):,} possible comparisons.")
    print("  Each customer was paired with the closest profile after putting the")
    print("  matching measures on comparable scales. A comparison customer can be reused.")
    print(f"  Matching used {', '.join(fields.values())}.")
    print(f"  The closest pair was row {left.name} ({describe_outcome(left)}) and "
          f"row {right.name} ({describe_outcome(right)}).")
    changes = [f"{label}, {left[field]:g} vs {right[field]:g}"
               for field, label in fields.items() if left[field] != right[field]]
    if changes:
        print("  The closest profiles differed on these measures.")
        for change in changes:
            print(f"    {change}")
    else:
        print("  The two customers have identical values on the matching measures.")

    gaps = matches[columns].mean() - target[columns].mean()
    largest = (gaps.abs() / scale.scale_).idxmax()
    print(f"  Across all matched pairs, the largest average gap relative to normal")
    print(f"  variation was in {fields[largest]} "
          f"({target[largest].mean():.1f} vs {matches[largest].mean():.1f}).")


def campaign_result(row):
    response = "responded" if row["RESPONSE"] == 1 else "did not respond"
    return f"{row['RECENCY']:g} days since last purchase, {response}"


def deal_result(row):
    return f"{row['NUMDEALSPURCHASES']:g} of {row['PURCHASES']:g} purchases on deal"


def main():
    customers = load_customers()
    customers["PURCHASES"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))

    print("CSV row numbers count the header as row 1.")
    print("\nWho still responds after more than two months without buying?")
    lapsed = customers.loc[customers["RECENCY"].gt(60)]
    print("  Using more than 60 days as the cutoff, compare customers who did")
    print("  and did not respond to the last campaign within that same group.")
    compare_neighbors(
        lapsed.loc[lapsed["RESPONSE"].eq(0)],
        lapsed.loc[lapsed["RESPONSE"].eq(1)],
        {**PROFILE, "RECENCY": FIELDS["RECENCY"],
         "ACCEPTEDCMPOVERALL": FIELDS["ACCEPTEDCMPOVERALL"]},
        campaign_result,
    )

    print("\nWhat differs between mostly discount and mostly full-price shoppers?")
    deals = customers["NUMDEALSPURCHASES"]
    purchases = customers["PURCHASES"]
    valid = purchases.gt(0) & deals.ge(0) & deals.le(purchases)
    share = deals.div(purchases.where(valid))
    print("  A majority means more than half of recorded purchases. Purchases")
    print("  without a recorded deal stand in for full-price purchases. Even")
    print("  splits and missing or inconsistent counts are left out.")
    compare_neighbors(
        customers.loc[share.gt(0.5)],
        customers.loc[share.lt(0.5)],
        {**PROFILE, "RECENCY": FIELDS["RECENCY"]},
        deal_result,
    )

    print("\nThese are historical comparisons. They do not establish what will")
    print("change someone's shopping or response to a new offer.")


if __name__ == "__main__":
    main()
