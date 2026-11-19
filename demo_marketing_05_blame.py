"""Describe last-campaign nonresponders and frequent website visitors."""

from statistics import NormalDist

import ezr
from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_03_certify import compare
from demo_marketing_04_flow import RESPONSE


def describe(groups, columns, measures):
    # Adjust for checking several measures in each comparison.
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(measures)))
    for name, label in measures.items():
        result = compare(groups, columns[name], critical)
        if result is not None:
            first, second, low, high = result
            detail = " (no clear difference)" if low <= 0 <= high else ""
            print(f"  {label} — {first:,.1f} vs {second:,.1f}{detail}")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt: col.at for col in table.cols.values()}
    response = columns[RESPONSE]
    ignored, accepted = campaign = [
        [row for row in table.rows if row[response] == reply] for reply in (0, 1)
    ]

    print("What do customers who ignored the last campaign have in common?")
    print(f"{len(ignored):,} customers did not accept the last offer and "
          f"{len(accepted):,} accepted it.")
    print("On average, customers who passed had gone longer since their last "
          "purchase, had spent less, and had accepted fewer earlier offers.")
    print("Group averages below show customers who passed first.")
    describe(campaign, columns, {
        "RECENCY": "Days since last purchase",
        "MNTTOTAL": "Total spending in the recorded history",
        "ACCEPTEDCMPOVERALL": "Earlier offers accepted",
    })

    web, catalog, store = CHANNELS
    visits = "NUMWEBVISITSMONTH+"
    visit_at, web_at = columns[visits], columns[web]
    frequent = [row for row in table.rows
                if row[visit_at] != "?" and row[visit_at] >= 7 and row[web_at] != "?"]
    light, regular = browsing = [
        [row for row in frequent if (row[web_at] <= 2) == few] for few in (True, False)
    ]

    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    print(f"Among {len(frequent):,} customers with at least 7 visits in the recorded month, "
          f"{len(light):,} made 0–2 online purchases in the recorded purchase history "
          f"and {len(regular):,} made 3 or more.")
    print("Light online buyers also bought less in stores and through the catalog. "
          "They had lower recorded incomes and spent less overall.")
    print("Group averages below show light online buyers first.")
    describe(browsing, columns, {
        visits: "Website visits in the recorded month",
        web: "Online purchases",
        store: "In-store purchases",
        catalog: "Catalog purchases",
        "INCOME": "Recorded income",
        "MNTTOTAL": "Total spending in the recorded history",
    })
    print("Frequent visits alone are a weak signal for paid outreach. "
          "These records show shopping patterns and leave the reason for any "
          "individual visit unknown.")


if __name__ == "__main__":
    main()
