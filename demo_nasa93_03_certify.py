"""Check two proposed staffing and schedule effects in NASA93."""
import numpy as np
import pandas as pd

from demo_marketing_03_certify import compare
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE


def report(projects, rating, level, outcome, groups, unit, conclusions):
    sample = projects.dropna(subset=[rating, SIZE, outcome]).copy()
    selected = sample[rating].eq(level)
    # Work on the log scale so unusually large rates do not dominate.
    sample["log_rate"] = np.log(sample[outcome] / sample[SIZE])
    (selected_mean, other_mean), bounds = compare(
        sample, selected, ["log_rate"], confidence=0.975
    )
    gap, low, high = np.expm1(
        [selected_mean[0] - other_mean[0], bounds.low[0], bounds.high[0]]
    )
    print(conclusions[0] if high < 0 else conclusions[1] if low > 0 else
          "The data do not show a clear difference.")
    print(f"Compared {selected.sum()} {groups[0]} with {(~selected).sum()} {groups[1]}.")
    print(f"Typical rates were {np.exp(selected_mean[0]):.1f} vs "
          f"{np.exp(other_mean[0]):.1f} {unit} per 1,000 delivered lines.")
    print(f"Estimated difference {gap:+.1%} (uncertainty range {low:+.1%} to {high:+.1%}).")


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    print("Do projects with top-rated analysts need less effort?")
    report(
        projects, "acap", "vh", EFFORT,
        ("projects with very-high-rated analysts", "projects with high or nominal ratings"),
        "staff-months",
        ("Yes, top-rated teams used less effort per 1,000 delivered lines.",
         "Top-rated teams used more effort per 1,000 delivered lines."),
    )

    print("\nDoes squeezing the schedule lead to buggier software?")
    report(
        projects, "sced", "l", DEFECTS,
        ("projects with compressed schedules", "projects with nominal schedules"),
        "expected defects",
        ("Compressed schedules had fewer expected defects per 1,000 delivered lines.",
         "Compressed schedules had more expected defects per 1,000 delivered lines."),
    )
    print("JPL experts supplied expected defect counts. Actual bugs shipped remain unverified.")
    print("Source for defect counts: https://openscience.us/repo/effort/cocomo/nasa93.html")

    print("\nTypical rates are geometric averages. The bootstrap ranges account for testing")
    print("both questions together at 95% confidence. Project differences beyond code size")
    print("could explain the gaps, so these comparisons cannot establish cause and effect.")


if __name__ == "__main__":
    main()
