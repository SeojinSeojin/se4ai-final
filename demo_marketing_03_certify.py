"""Compare customer groups on shopping behavior and campaign response."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import LinearRegression


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "MNTTOTAL": "Total recorded spending",
    "NUMDEALSPURCHASES+": "Purchases made with a deal",
    "NUMWEBPURCHASES+": "Online purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "In-store purchases",
}
CAMPAIGNS = {
    "RESPONSE+": "Responded to the latest campaign",
    "ACCEPTEDCMPOVERALL": "Accepted at least one earlier campaign",
}


def compare(group, outcomes, labels, group_names, rates=False):
    """Fit group averages and compute Welch intervals for their differences."""
    # Keep each comparison usable even if an unrelated measurement is missing.
    tail_probability = 0.05 / (2 * len(labels))
    intervals = {}
    print(f"  Comparing {group_names[0]} with {group_names[1]}.")
    print("  The ranges give 95% confidence across the comparisons in this question.")
    for column, label in labels.items():
        values = outcomes[column].dropna()
        membership = group.loc[values.index].dropna()
        values = values.loc[membership.index]
        selected = membership.to_numpy(dtype=bool)
        target = values.to_numpy(dtype=float) * (100 if rates else 1)
        samples = [target[selected], target[~selected]]
        counts = np.array([len(sample) for sample in samples])
        if counts.min() < 2:
            print(f"  {label} — too few records to compare.")
            continue

        # With a single binary predictor, the intercept is the comparison
        # group mean and the fitted coefficient is the difference in means.
        model = LinearRegression().fit(selected.reshape(-1, 1), target)
        difference = model.coef_[0]
        baseline = model.intercept_
        variance_terms = np.array([sample.var(ddof=1) for sample in samples]) / counts
        variance = variance_terms.sum()
        margin = 0.0
        if variance > 0:
            degrees = variance**2 / np.sum(variance_terms**2 / (counts - 1))
            margin = t.isf(tail_probability, degrees) * np.sqrt(variance)

        lower, upper = difference - margin, difference + margin
        intervals[column] = (lower, upper)
        suffix = "%" if rates else ""
        gap_unit = " percentage points" if rates else ""
        print(
            f"  {label} — {baseline + difference:,.1f}{suffix} (n={counts[0]:,}) "
            f"vs {baseline:,.1f}{suffix} (n={counts[1]:,}). "
            f"Gap {difference:+,.1f}{gap_unit}, range {lower:+,.1f} to {upper:+,.1f}."
        )
    return intervals


def main():
    customers = pd.read_csv(DATA, na_values="?")

    print("Do families with teenagers really shop differently?")
    teens = customers["TEENHOME"]
    shopping = compare(
        teens.gt(0).where(teens.notna()),
        customers,
        SHOPPING,
        ("customers with teenagers at home", "customers without teenagers at home"),
    )
    differences = [
        f"{SHOPPING[column].lower()} was {'higher' if lower > 0 else 'lower'}"
        if column == "MNTTOTAL"
        else f"{SHOPPING[column].lower()} were {'more' if lower > 0 else 'less'} frequent"
        for column, (lower, upper) in shopping.items()
        if lower > 0 or upper < 0
    ]
    if differences:
        print("  Yes, in this customer file. In households with teenagers:")
        for difference in differences:
            print(f"  - {difference.capitalize()}.")
    else:
        print("  The file gives no clear evidence of different shopping habits on these measures.")
    uncertain = [SHOPPING[column] for column, (lo, hi) in shopping.items() if lo <= 0 <= hi]
    if uncertain:
        print(f"  The evidence is inconclusive for {', '.join(uncertain).lower()}.")

    print("\nDo our big wine buyers really respond to campaigns more than everyone else?")
    wine = customers["MNTWINES"]
    cutoff = wine.quantile(0.75)
    print(f"  Big wine buyers are the top quarter by recorded wine spending ({cutoff:g} or more).")
    outcomes = customers[list(CAMPAIGNS)].copy()
    prior = outcomes["ACCEPTEDCMPOVERALL"]
    outcomes["ACCEPTEDCMPOVERALL"] = prior.gt(0).where(prior.notna())
    campaign = compare(
        wine.ge(cutoff).where(wine.notna()),
        outcomes,
        CAMPAIGNS,
        ("big wine buyers", "all other customers"),
        rates=True,
    )
    latest = campaign.get("RESPONSE+", (0, 0))
    earlier = campaign.get("ACCEPTEDCMPOVERALL", (0, 0))
    if latest[0] > 0 and earlier[0] > 0:
        print("  Yes. Big wine buyers responded more often to the latest campaign")
        print("  and were more likely to have accepted an earlier offer.")
    elif latest[0] > 0:
        print("  Yes for the latest campaign. The earlier offers give less clear evidence.")
    elif latest[1] < 0:
        print("  Big wine buyers responded less often to the latest campaign.")
    else:
        print("  The file gives no clear evidence of a higher response rate for the latest campaign.")
    print("\nThese are historical group comparisons. They do not measure how many extra")
    print("purchases or responses a mailing or phone call would generate.")


if __name__ == "__main__":
    main()
