"""Check two budgeting claims against the NASA93 project data."""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.utils import resample

from demo_nasa93_01_remember import RATINGS, load_customers


def compare(projects, group, outcome):
    other = "compressed schedule" if group == "top analysts" else "top analysts"
    controls = ["Kloc+", "cplx", "pcap", other]
    data = projects[[group, *controls, outcome]].dropna()
    inputs = data[[group, *controls]].astype(float)
    # Fit on a log scale so the group coefficient represents a relative difference.
    inputs["Kloc+"] = np.log(inputs["Kloc+"])
    inputs = inputs.to_numpy()
    outcomes = np.log(data[outcome].to_numpy())

    model = LinearRegression()
    estimate = model.fit(inputs, outcomes).coef_[0]
    rng = np.random.RandomState(42)
    draws = []
    for _ in range(3000):
        sample_inputs, sample_outcomes = resample(
            inputs, outcomes, stratify=inputs[:, 0], random_state=rng
        )
        draws.append(model.fit(sample_inputs, sample_outcomes).coef_[0])
    # Bonferroni intervals for the two questions, at 95% joint confidence.
    low, high = np.quantile(draws, [0.0125, 0.9875])
    count = int(inputs[:, 0].sum())
    return count, len(data) - count, np.expm1([estimate, low, high])


def report(projects, group, outcome, comparison, unit):
    count, others, (estimate, low, high) = compare(projects, group, outcome)
    print(f"Compared {count} projects {comparison[0]} with {others} {comparison[1]}.")
    print(f"Estimated difference in typical {unit} {estimate:+.0%} "
          f"(uncertainty range {low:+.0%} to {high:+.0%}).")
    return low, high


def main():
    projects = load_customers("nasa93dem.csv")
    levels = {code: level for level, code in enumerate(RATINGS)}
    for field in ("cplx", "pcap"):
        projects[field] = projects[field].str.strip().map(levels)
    analysts = projects["acap"].str.strip().map(levels)
    schedules = projects["sced"].str.strip()
    projects["top analysts"] = analysts.eq(levels["vh"]).where(analysts.notna())
    projects["compressed schedule"] = schedules.map({"l": True, "n": False})

    print("Comparisons account for delivered code size, product complexity, "
          "programmer capability and the other rating being studied.")
    print("The two bootstrap ranges have a combined confidence level of about 95%.")

    print("\nDo top-rated analysts use fewer staff-months?")
    low, high = report(
        projects, "top analysts", "Effort-",
        ("with very-high-rated analysts", "with high or nominal ratings"), "staff-months"
    )
    if high < 0:
        print("Yes, the historical comparison points to lower effort. "
              "The records alone cannot show how much a staffing change would save.")
    elif low > 0:
        print("The historical comparison points to higher effort for the top-rated group.")
    else:
        print("The range includes no difference, so the effort savings are uncertain.")

    print("\nDo compressed schedules produce buggier software?")
    low, high = report(
        projects, "compressed schedule", "Defects-",
        ("with compressed schedules", "with nominal schedules"), "expected defects"
    )
    if low > 0:
        print("Compressed schedules are associated with higher defect estimates.")
    elif high < 0:
        print("Compressed schedules are associated with lower defect estimates.")
    else:
        print("The estimates leave the direction of the difference uncertain.")
    print("Actual shipped quality remains unknown. JPL experts added expected defect "
          "counts to NASA93-dem.\nSource https://openscience.us/repo/effort/cocomo/nasa93.html")


if __name__ == "__main__":
    main()
