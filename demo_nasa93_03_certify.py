"""Check staffing and schedule associations in the NASA project history."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.utils import resample

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, RATINGS, SIZE


def main():
    controls = ["cplx", "rely", "pcap"]
    outcomes = [EFFORT, DEFECTS]
    fields = [SIZE, "acap", "sced", *controls, *outcomes]
    history = pd.read_csv(DATA, skipinitialspace=True, na_values="?").dropna(subset=fields)
    top = history["acap"].eq("vh")
    compressed = history["sced"].eq("l")

    # At a fixed delivered size, a percentage change in defects is also
    # the same percentage change in defects per thousand lines.
    features = pd.get_dummies(history[controls], drop_first=True, dtype=float)
    features.insert(0, SIZE, np.log(history[SIZE]))
    features.insert(0, "compressed", compressed)
    features.insert(0, "top", top)
    x = features.to_numpy(dtype=float)
    y = np.log(history[outcomes].to_numpy())

    def gaps(rows):
        coefficients = LinearRegression().fit(x[rows], y[rows]).coef_
        return np.expm1([coefficients[0, 0], coefficients[1, 1]]) * 100

    # Resample project IDs so both records for a repeated ID stay together.
    projects = list(history.groupby("idX").indices.values())
    project_indices = np.arange(len(projects))
    random = np.random.RandomState(42)
    draws = [
        gaps(np.concatenate([projects[i] for i in resample(project_indices, random_state=random)]))
        for _ in range(5000)
    ]
    # Bonferroni intervals give roughly 95% joint coverage for the two asks.
    intervals = np.percentile(draws, [1.25, 98.75], axis=0).T

    print(f"NASA project history | {len(history)} records across {len(projects)} project IDs")
    print("The comparisons account for delivered code size, product complexity,")
    print("required reliability, programmer capability and the other rating under study.")
    print("The two uncertainty ranges have roughly 95% joint confidence.")
    for question, group, labels, measure, expected, gap, (low, high) in zip(
        ["Do top-rated analysts need less effort?", "Do squeezed schedules yield buggier software?"],
        [top, compressed],
        [(f"{RATINGS['vh']} analyst capability", "high or nominal analyst capability"),
         ("compressed schedule", "nominal schedule")],
        ["staff-months", "defects per thousand lines of code"],
        [-1, 1],
        gaps(np.arange(len(history))),
        intervals,
    ):
        print(f"\n{question}")
        print(f"  Compared {group.sum()} records with {labels[0]} against "
              f"{(~group).sum()} with {labels[1]}.")
        print(f"  The estimated difference in {measure} was {gap:+.0f}% "
              f"(range {low:+.0f}% to {high:+.0f}%).")
        if low > 0 or high < 0:
            direction = "less" if high < 0 else "more"
            answer = "Yes" if np.sign(gap) == expected else "The data point the other way"
            print(f"  {answer}. The first group was associated with {direction} {measure}.")
        else:
            direction = "fewer" if expected < 0 else "more"
            print(f"  There is no clear evidence of {direction} {measure}. The range includes zero.")

    print("\nThe file gives defect totals without saying when the defects were found.")
    print("These historical comparisons show associations. A causal claim would "
          "require evidence that separates staffing or schedule decisions from other project differences.")


if __name__ == "__main__":
    main()
