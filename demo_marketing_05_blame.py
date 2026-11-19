"""Compare customers who ignored the campaign and frequent web visitors."""

import ezr
from demo_marketing_01_remember import PURCHASE_CHANNELS
from demo_marketing_02_guess import RESPONSE
from demo_marketing_03_certify import split, values


WEB, CATALOG, STORE = PURCHASE_CHANNELS
SHOPPING = {
    "MNTTOTAL": "Total spend",
    "MNTWINES": "Wine spend",
    "RECENCY": "Days since last purchase",
    WEB: "Online purchases",
    CATALOG: "Catalog purchases",
    STORE: "In-store purchases",
    "NUMDEALSPURCHASES+": "Purchases made with a deal",
    "INCOME": "Household income",
    "KIDHOME": "Young children at home",
    "TEENHOME": "Teens at home",
}


def compare(names, first, second, metrics):
    for name, label in metrics.items():
        column = names.index(name)
        a, b = values(first, column), values(second, column)
        if len(a) >= 2 and len(b) >= 2:
            avg_a, avg_b = (ezr.mid(ezr.adds(group)) for group in (a, b))
            detail = " (similar patterns)" if ezr.same(a, b) else ""
            print(f"  {label}: {avg_a:,.1f} vs. {avg_b:,.1f}{detail}")


def main():
    source = ezr.csv("data/Marketing_Analytics.csv")
    names = next(source)
    rows = list(source)

    responders, ignored = split(rows, names.index(RESPONSE), 0)
    print("What do customers who ignored the last campaign have in common?")
    print("  They spent less, especially on wine, and had gone longer since their last purchase.")
    print(f"  Averages for {len(ignored):,} customers with no recorded response "
          f"vs. {len(responders):,} who responded:")
    compare(names, ignored, responders, SHOPPING)

    frequent, _ = split(rows, names.index("NUMWEBVISITSMONTH+"), 6)
    buyers, light = split(frequent, names.index(WEB), 2)
    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    print("  The frequent visitors who rarely bought online also bought less in stores "
          "and through the catalog. They tended to be lighter shoppers across channels.")
    print(f"  Among customers with at least 7 web visits in a month, "
          f"{len(light):,} of {len(light) + len(buyers):,} had 0–2 recorded online purchases.")
    print(f"  Averages for those {len(light):,} visitors vs. "
          f"{len(buyers):,} frequent visitors with 3 or more online purchases:")
    compare(names, light, buyers, {name: SHOPPING[name] for name in SHOPPING if name != WEB})
    print("  These records show shopping habits. They cannot tell us what visitors "
          "were looking for or what stopped them from placing an order.")


if __name__ == "__main__":
    main()
