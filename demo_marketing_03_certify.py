"""Check two customer group differences in the retailer's records."""

from scipy.stats import fisher_exact, ttest_ind

from demo_marketing_01_remember import load_customers


def compare_shopping(customers):
    measures = {
        "NUMSTOREPURCHASES": "In-store purchases",
        "NUMWEBPURCHASES": "Online purchases",
        "NUMCATALOGPURCHASES": "Catalog purchases",
        "MNTTOTAL": "Total spend",
    }
    known = customers.dropna(subset=["TEENHOME"])
    with_teens = known["TEENHOME"].gt(0)
    findings = []
    print("DO HOUSEHOLDS WITH TEENAGERS SHOP DIFFERENTLY?")
    print(f"Comparing {with_teens.sum():,} customers with teens at home "
          f"and {(~with_teens).sum():,} without.")
    for column, label in measures.items():
        teens = known.loc[with_teens, column].dropna()
        others = known.loc[~with_teens, column].dropna()
        p_value = ttest_ind(teens, others, equal_var=False).pvalue
        if p_value < 0.05 / len(measures):
            findings.append(label.lower())
        else:
            label += " (difference uncertain)"
        print(f"  {label} per customer: {teens.mean():,.2f} with teens "
              f"vs. {others.mean():,.2f} without.")
    if findings:
        print(f"Yes. The evidence supports differences in {', '.join(findings)} "
              "after accounting for the four comparisons.")
    else:
        print("The data do not show a clear difference across these shopping measures.")


def compare_wine_response(customers):
    wine = customers["MNTWINES"]
    cutoff = wine.quantile(0.75)
    response = customers.loc[wine.notna(), "RESPONSE"]
    response = response[response.isin([0, 1])]
    big = wine.loc[response.index].ge(cutoff)
    buyers, others = response[big], response[~big]
    buyer_yes, other_yes = int(buyers.sum()), int(others.sum())
    _, p_value = fisher_exact([
        [buyer_yes, len(buyers) - buyer_yes],
        [other_yes, len(others) - other_yes],
    ])
    gap = buyers.mean() - others.mean()

    print("\nDO BIG WINE BUYERS RESPOND MORE OFTEN?")
    print(f"Big wine buyers are the top quarter by wine spend, including ties "
          f"at the cutoff of {cutoff:,.0f}.")
    print(f"On the recorded campaign, {buyers.mean():.1%} of big wine buyers said yes "
          f"({buyer_yes:,} of {len(buyers):,}), compared with {others.mean():.1%} "
          f"of other customers ({other_yes:,} of {len(others):,}).")
    if gap > 0 and p_value < 0.05:
        print(f"Yes. Big wine buyers responded {gap * 100:.1f} percentage points "
              "more often, a statistically clear gap in this campaign.")
    else:
        print("The data do not show a clear increase in response among big wine buyers.")


def main():
    customers = load_customers()
    compare_shopping(customers)
    compare_wine_response(customers)
    print("\nThese comparisons describe past behavior. They cannot establish what caused "
          "the differences or how much extra response a new mailing or call would generate.")


if __name__ == "__main__":
    main()
