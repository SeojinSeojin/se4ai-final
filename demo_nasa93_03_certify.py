"""Compare NASA93 project outcomes with size and project ratings held fixed."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
RATING = {"vl": 1, "l": 2, "n": 3, "h": 4, "vh": 5, "xh": 6}


def compare(projects, outcome, rating, level, controls):
    data = projects[[outcome, rating, "Kloc+", *controls]].dropna()
    data = data.loc[(data["Kloc+"] > 0) & (data[outcome] > 0)]
    exposed = data[rating].eq(level)
    # Use log size and outcome for a proportional comparison at the same size.
    # Ordinal controls enter as one step per rating level.
    features = np.column_stack(
        [exposed, np.log(data["Kloc+"]), *(data[col] for col in controls)]
    )
    target = np.log(data[outcome].to_numpy())
    model = LinearRegression().fit(features, target)

    rng = np.random.default_rng(93)
    estimates = []
    for rows in rng.integers(len(data), size=(4000, len(data))):
        sample = LinearRegression().fit(features[rows], target[rows])
        if sample.rank_ == features.shape[1]:
            estimates.append(sample.coef_[0])
    low, high = np.percentile(estimates, [2.5, 97.5])
    change = 100 * np.expm1([model.coef_[0], low, high])
    return change, int(exposed.sum()), int((~exposed).sum())


def describe(change):
    direction = "lower" if change < 0 else "higher"
    return f"{abs(change):.0f}% {direction}"


def main():
    projects = pd.read_csv(DATA, dtype=str, skipinitialspace=True)
    for name in projects:
        if name.endswith("X"):
            continue
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = (
            pd.to_numeric(values, errors="raise")
            if name[0].isupper()
            else values.map(RATING)
        )

    controls = ["cplx", "rely", "pcap", "pmat"]
    (effect, low, high), top, other = compare(
        projects, "Effort-", "acap", RATING["vh"], ["sced", *controls]
    )
    print("Do projects with top-rated analysts use less effort?")
    if high < 0:
        print("Yes, in these historical projects. The adjusted comparison favors top-rated analysts.")
    elif low > 0:
        print("The comparison points the other way. Top-rated teams used more effort.")
    else:
        print("The historical projects give no clear answer. The range includes no difference.")
    print(
        f"Staff-months were estimated to be {describe(effect)} for very-high-rated "
        f"analyst teams ({top} projects) versus high or nominal teams ({other})."
    )
    print(f"95% confidence interval runs from {describe(low)} to {describe(high)}.")
    print("The staffing comparison is observational. Project assignments may explain part of the difference.")

    (effect, low, high), compressed, nominal = compare(
        projects, "Defects-", "sced", RATING["l"], ["acap", *controls]
    )
    print("\nDoes compressing the schedule produce buggier software?")
    print("These data cannot settle that question. The defect counts are COQUALMO estimates.")
    print(
        f"The estimated defect count was {describe(effect)} for compressed schedules "
        f"({compressed} projects) versus nominal schedules ({nominal})."
    )
    print(f"95% confidence interval runs from {describe(low)} to {describe(high)}.")
    print("Actual defect records would be needed to tell whether compressed projects shipped with more bugs.")

    print(
        "\nBoth comparisons account for code size, complexity, required reliability, "
        "programmer capability, and process maturity. The effort comparison also "
        "accounts for schedule rating, and the defect comparison for analyst rating. "
        "The uncertainty ranges come from resampling projects."
    )
    # Dataset provenance: "Case-Based Reasoning vs Parametric Models", section 4.
    # https://citeseerx.ist.psu.edu/document?doi=1fe37253b10eb6cb2522e24ed5a3484ac0211dd1&repid=rep1&type=pdf


if __name__ == "__main__":
    main()
