"""Screen NASA93 effort records and compare effort with historical expectations."""

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from demo_nasa93_01_remember import DEFECTS, EFFORT, SIZE
from demo_nasa93_02_guess import load_projects, make_estimator


def project_label(projects, index):
    return f"Project {projects.at[index, 'idX']} (CSV line {index + 2})"


def flag_records(projects):
    invalid = projects[[SIZE, EFFORT]].le(0).any(axis=1) | projects[DEFECTS].lt(0)
    complete = projects[[SIZE, EFFORT]].notna().all(axis=1)
    valid = projects.loc[complete & ~invalid]
    log_rate = np.log(valid[EFFORT] / valid[SIZE])
    median = log_rate.median()
    spread = 1.4826 * (log_rate - median).abs().median()
    margin = 3.5 * spread
    extremes = log_rate.index[(log_rate - median).abs().gt(margin)] if spread > 0 else []
    flagged = invalid.copy()
    flagged.loc[extremes] = True

    print("1. Which records should Morgan check for possible typos?")
    print(f"Flagged {flagged.sum()} of {len(projects)} records. The screen checks for "
          "nonpositive size or effort, negative defects, and unusually high or low "
          "staff-months per thousand lines of code.")
    if spread > 0:
        low, high = np.exp([median - margin, median + margin])
        print(f"The typical rate is {np.exp(median):.1f} staff-months per thousand lines. "
              f"We flag rates below {low:.1f} or above {high:.1f} based on how widely "
              "rates vary across projects.")
    print("Check the original records and units before treating a flag as an error.")
    for index, row in projects.loc[flagged].iterrows():
        detail = (f"{row[EFFORT] / row[SIZE]:,.1f} staff-months per thousand lines"
                  if not invalid.at[index] else f"check size, effort and defect values "
                  f"(recorded defects {row[DEFECTS]:g})")
        print(f"  {project_label(projects, index)} — {row[SIZE]:g} thousand lines, "
              f"{row[EFFORT]:,.1f} staff-months, {detail}.")
    return flagged


def compare_effort(projects, ratings, flagged):
    history = projects.loc[~flagged].dropna(subset=[SIZE, EFFORT])
    print("\n2. Which projects used much more or less effort than expected?")
    print(f"Compared {len(history)} of {len(projects)} projects with recorded size and "
          "effort that passed the typo screen. Each estimate uses the other eligible "
          "projects and accounts for delivered code size and project ratings, such as "
          "complexity and team capability.")
    if len(history) < 2:
        print("  Too few eligible projects to estimate expected effort.")
        return

    predictions = cross_val_predict(make_estimator(ratings), history[[SIZE, *ratings]],
                                    history[EFFORT], cv=LeaveOneOut())
    expected = pd.Series(predictions, index=history.index)
    actual = history[EFFORT]
    ratios = actual / expected
    print("Showing up to five projects in each direction with the largest proportional "
          "gaps. These comparisons use historical estimates of expected effort.")
    for heading, ranked in [
        ("Much more effort than expected", ratios[ratios.ge(2)].nlargest(5)),
        ("Much less effort than expected", ratios[ratios.le(0.5)].nsmallest(5)),
    ]:
        print(heading + " (at least a factor of two)")
        if ranked.empty:
            print("  No projects met this cutoff.")
        for index, ratio in ranked.items():
            print(f"  {project_label(projects, index)} — {actual.at[index]:,.1f} staff-months "
                  f"vs. {expected.at[index]:,.1f} expected ({ratio:.2f}× expected, "
                  f"{actual.at[index] - expected.at[index]:+,.1f} staff-months).")


def main():
    projects, ratings = load_projects()
    flagged = flag_records(projects)
    compare_effort(projects, ratings, flagged)


if __name__ == "__main__":
    main()
