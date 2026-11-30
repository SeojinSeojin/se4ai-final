"""Compare household shopping and campaign response in the marketing data."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "MNTTOTAL": "Total recorded product spend",
    "MNTWINES": "Wine spend",
    "NUMDEALSPURCHASES+": "Purchases made on deals",
    "NUMWEBPURCHASES+": "Online purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "In-store purchases",
}
PAST_CAMPAIGNS = [f"ACCEPTEDCMP{number}" for number in range(1, 6)]


def compare(cohort, outcomes, rng):
    """Fit group averages and bootstrap the gaps by resampling customer rows."""
    y = outcomes.to_numpy()
    group = cohort.to_numpy(dtype=int)
    other = np.flatnonzero(group == 0)
    selected = np.flatnonzero(group == 1)
    design = group[:, None]
    model = LinearRegression().fit(design, y)
    means = model.predict([[0], [1]])
    gaps = model.coef_[:, 0]
    draws = np.empty((3000, y.shape[1]))
    for i in range(len(draws)):
        rows = np.concatenate([
            rng.choice(other, size=other.size),
            rng.choice(selected, size=selected.size),
        ])
        draws[i] = LinearRegression().fit(design[rows], y[rows]).coef_[:, 0]

    # Bonferroni intervals keep the overall error rate at 5% across the outcomes.
    tail = 0.05 / (2 * y.shape[1])
    lower, upper = np.quantile(draws, [tail, 1 - tail], axis=0)
    return len(selected), len(other), means, gaps, lower, upper


def main():
    rng = np.random.default_rng(42)
    data = pd.read_csv(DATA, na_values="?")
    shopping = data[["TEENHOME", *SHOPPING]].dropna()
    n, rest, means, gaps, lower, upper = compare(
        shopping["TEENHOME"].gt(0), shopping[list(SHOPPING)], rng
    )
    different = (lower > 0) | (upper < 0)
    answer = "Yes, their shopping patterns differ." if different.any() else (
        "The data does not clearly establish a difference."
    )
    print(f"Do families with teenagers shop differently? {answer}")
    print(f"  Compared {n:,} households with teens and {rest:,} without teens.")
    for i, label in enumerate(SHOPPING.values()):
        print(
            f"  {label}: {means[1, i]:,.2f} with teens vs "
            f"{means[0, i]:,.2f} without. Gap {gaps[i]:+,.2f} "
            f"(range {lower[i]:+,.2f} to {upper[i]:+,.2f})."
        )
    print("  These ranges account for comparing six shopping measures at once.")

    print("\nDo big wine buyers respond to campaigns more often?")
    wine_cutoff = data["MNTWINES"].quantile(0.75)
    print(f"  Big wine buyers spent at least {wine_cutoff:,.0f} on wine "
          "(roughly the top quarter).")
    past = data[PAST_CAMPAIGNS].gt(0).any(axis=1).where(
        data[PAST_CAMPAIGNS].notna().all(axis=1)
    )
    response = pd.DataFrame({"Latest campaign": data["RESPONSE+"],
                             "At least one of five earlier campaigns": past})
    for label in response:
        sample = pd.concat([data["MNTWINES"], response[label]], axis=1).dropna()
        n, rest, means, gaps, lower, upper = compare(
            sample["MNTWINES"].ge(wine_cutoff), sample[[label]].astype(float), rng
        )
        if lower[0] > 0:
            answer = "Yes, big wine buyers responded more often."
        elif upper[0] < 0:
            answer = "Big wine buyers responded less often."
        else:
            answer = "The difference is uncertain."
        print(f"  {label}: {answer}")
        print(f"    {means[1, 0]:.1%} of {n:,} big wine buyers vs "
              f"{means[0, 0]:.1%} of {rest:,} other customers.")
        print(f"    Gap {100 * gaps[0]:+.1f} percentage points "
              f"(95% range {100 * lower[0]:+.1f} to {100 * upper[0]:+.1f}).")

    print("\nThese are historical comparisons. They do not measure how many extra "
          "responses a mailing or call would generate, or who will stay.")


if __name__ == "__main__":
    main()
