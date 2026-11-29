"""Flag suspect customer records and compare spending with similar households."""

from pathlib import Path

import pandas as pd
from sklearn.neighbors import NearestNeighbors


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PRODUCTS = {
    "MNTWINES": "wine spending",
    "MNTFRUITS": "fruit spending",
    "MNTMEATPRODUCTS": "meat spending",
    "MNTFISHPRODUCTS": "fish spending",
    "MNTSWEETPRODUCTS": "sweets spending",
    "MNTGOLDPRODS": "gold-product spending",
    "MNTTOTAL": "total spending",
    "MNTREGULARPRODS": "regular-product spending",
}
FAMILY = ["KIDHOME", "TEENHOME"]
PEER_LIMIT = 30
MIN_PEERS = 10
INCOME_WINDOW = 0.20
RESULT_LIMIT = 10


def load_records():
    records = pd.read_csv(DATA, na_values="?", dtype=str)
    records = records.loc[:, ~records.columns.str.endswith("X")]
    for name in records.columns:
        if name[0].isupper():
            records[name] = pd.to_numeric(records[name], errors="coerce")
    # The file has no customer ID. The first data record is on CSV line 2.
    records.index = pd.RangeIndex(2, len(records) + 2, name="CSV line")
    return records


def audit_records(records):
    print("1. Customer records to verify")
    print("CSV line numbers include the header as line 1.")
    income = records["INCOME"]
    low, high = income[income.gt(0)].quantile([0.005, 0.995])
    print(f"Unusual income means below {low:,.0f} or above {high:,.0f}, "
          "using the outer half percent on each side. Verify against the source.")

    checks = {
        "income": income.isna() | income.le(0) | income.lt(low) | income.gt(high),
        **{label: records[name].lt(0) for name, label in PRODUCTS.items()},
        "children at home": invalid_count(records["KIDHOME"]),
        "teens at home": invalid_count(records["TEENHOME"]),
    }
    flags = pd.DataFrame(checks, index=records.index)
    flagged = flags.loc[flags.any(axis=1)]
    columns = dict(zip(checks, ["INCOME", *PRODUCTS, *FAMILY]))
    print(f"{len(flagged):,} of {len(records):,} records have something to verify.")
    for line, row in flagged.iterrows():
        details = []
        for label in row.index[row]:
            value = records.at[line, columns[label]]
            formatted = "missing or unreadable" if pd.isna(value) else f"{value:,.0f}"
            details.append(f"{label} {formatted}")
        print(f"  Line {line:,} | " + ", ".join(details))
    print("A rare income can be real. A negative regular-product amount can arise "
          "when gold-product spending exceeds the recorded total under the file's "
          "subtraction formula.")


def invalid_count(values):
    return values.isna() | values.lt(0) | values.mod(1).ne(0)


def compare_spending(records):
    eligible = records["INCOME"].gt(0) & records["MNTTOTAL"].ge(0)
    for name in FAMILY:
        eligible &= ~invalid_count(records[name])
    results = []
    for _, households in records.loc[eligible].groupby(FAMILY):
        incomes = households[["INCOME"]].to_numpy()
        model = NearestNeighbors(n_neighbors=min(PEER_LIMIT + 1, len(households)))
        model.fit(incomes)
        distances, neighbors = model.kneighbors(incomes)
        spending = households["MNTTOTAL"].to_numpy()
        for position, (gaps, candidates) in enumerate(zip(distances, neighbors)):
            nearby = (candidates != position) & (gaps <= INCOME_WINDOW * incomes[position, 0])
            peers = candidates[nearby][:PEER_LIMIT]
            if len(peers) < MIN_PEERS:
                continue
            first, median, third = pd.Series(spending[peers]).quantile([0.25, 0.50, 0.75])
            spread = third - first
            actual = spending[position]
            results.append({
                "line": households.index[position],
                "actual": actual,
                "median": median,
                "gap": actual - median,
                "peers": len(peers),
                "high": actual > third + 1.5 * spread,
                "low": actual < first - 1.5 * spread,
            })

    print("\n2. Customers spending much more or less than similar households")
    print("Spending is the recorded total for wine, fruit, meat, fish and sweets.")
    print(f"Each comparison uses {MIN_PEERS} to {PEER_LIMIT} other customers with "
          "the same numbers of children and teens at home and income within 20%.")
    print("A customer is flagged when spending falls more than 1.5 times the width "
          "of the peers' middle half beyond either end of that middle half.")
    print(f"Compared {len(results):,} of {len(records):,} customers. The rest had "
          "missing or invalid comparison values or too few nearby peers.")

    for direction, heading, descending in [
        ("high", "Much higher spending", True),
        ("low", "Much lower spending", False),
    ]:
        flagged = sorted(
            (result for result in results if result[direction]),
            key=lambda result: result["gap"],
            reverse=descending,
        )
        print(f"\n{heading} | {len(flagged):,} flagged, "
              f"showing {min(len(flagged), RESULT_LIMIT)} with the largest gaps")
        for item in flagged[:RESULT_LIMIT]:
            customer = records.loc[item["line"]]
            print(
                f"  Line {item['line']:,} | income {customer['INCOME']:,.0f}, "
                f"{customer['KIDHOME']:.0f} children and {customer['TEENHOME']:.0f} teens | "
                f"spent {item['actual']:,.0f} vs peer median {item['median']:,.1f} "
                f"({item['gap']:+,.1f}, {item['peers']} peers)"
            )
    print("\nThese comparisons describe past spending. Campaign response and "
          "retention would need separate evidence.")


if __name__ == "__main__":
    customers = load_records()
    audit_records(customers)
    compare_spending(customers)
