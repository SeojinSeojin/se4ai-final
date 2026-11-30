"""Estimate two size-adjusted associations in the NASA93-dem project data."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
CONTROLS = ["cplx", "rely", "pcap", "pmat"]
RESAMPLES = 4000


def load_projects():
    projects = pd.read_csv(DATA, dtype=str)
    projects.columns = projects.columns.str.strip()
    projects = projects.loc[:, ~projects.columns.str.endswith("X")].copy()
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = (
            pd.to_numeric(values) if name[0].isupper() else values
        )
    return projects


def estimate(projects, outcome, factor, levels, comparison):
    columns = ["Kloc+", "acap", "sced", *CONTROLS, outcome]
    sample = projects[columns].dropna()
    sample = sample.loc[
        sample["acap"].isin(["n", "h", "vh"])
        & sample["sced"].isin(["l", "n"])
        & sample["Kloc+"].gt(0)
        & sample[outcome].gt(0)
    ]
    factors = pd.DataFrame({
        "acap": sample["acap"].eq("vh"),
        "sced": sample["sced"].eq("l"),
    })
    controls = pd.get_dummies(sample[CONTROLS], drop_first=True, dtype=float)
    design = np.column_stack([factors, np.log(sample["Kloc+"]), controls])
    response = np.log(sample[outcome].to_numpy())
    index = factors.columns.get_loc(factor)
    exposed = np.flatnonzero(factors[factor].to_numpy())
    reference = np.flatnonzero(~factors[factor].to_numpy())

    model = LinearRegression()
    model.fit(design, response)
    effect = model.coef_[index]

    # Keep both comparison groups represented in every bootstrap fit.
    rng = np.random.default_rng(93)
    draws = np.empty(RESAMPLES)
    for draw in range(RESAMPLES):
        rows = np.concatenate([
            rng.choice(exposed, size=len(exposed), replace=True),
            rng.choice(reference, size=len(reference), replace=True),
        ])
        model.fit(design[rows], response[rows])
        draws[draw] = model.coef_[index]

    low, high = np.percentile(draws, [2.5, 97.5])
    change, lower, upper = 100 * np.expm1([effect, low, high])
    print(f"Compared {len(exposed)} {levels[0]} with "
          f"{len(reference)} {levels[1]} ({len(projects) - len(sample)} rows excluded).")
    print(f"Adjusted difference in {comparison}: {change:+.1f}%.")
    print(f"95% bootstrap interval: {lower:+.1f}% to {upper:+.1f}%.")
    return lower, upper


def main():
    projects = load_projects()
    print("NASA93-dem | Historical software project evidence")
    print()
    print("1. Do top-rated analysts need less effort?")
    low, high = estimate(
        projects, "Effort-", "acap",
        ("very-high-rated records", "nominal- or high-rated records"),
        "typical effort in staff-months",
    )
    if high < 0:
        print("Yes, in these records the top rating is associated with lower effort.")
    elif low > 0:
        print("The records point the other way. The top rating is associated with higher effort.")
    else:
        print("The records leave this uncertain. The range includes no difference in effort.")

    print()
    print("2. Does squeezing the schedule produce buggier software?")
    low, high = estimate(
        projects, "Defects-", "sced",
        ("compressed-schedule records", "nominal-schedule records"),
        "typical expected defects",
    )
    if low > 0:
        print("Compressed schedules are associated with higher expected defect counts.")
    elif high < 0:
        print("Compressed schedules are associated with lower expected defect counts.")
    else:
        print("The expected defect counts leave this uncertain. The range includes no difference.")
    print("JPL experts added expected defect counts to NASA93-dem. "
          "How compression affects bugs in shipped software remains unknown.")
    print("Dataset documentation: https://openscience.us/repo/effort/cocomo/nasa93.html")

    print()
    print("The comparisons account for code size, complexity, required reliability, "
          "programmer capability, process maturity, and the other rating in this analysis.")
    print("Typical values are fitted geometric means. The intervals come from "
          "resampling project records within each comparison group.")
    print("These historical comparisons show associations. The causal effect "
          "of changing staffing or deadlines remains unknown.")


if __name__ == "__main__":
    main()
