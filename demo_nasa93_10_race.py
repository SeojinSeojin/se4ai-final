"""Replay two NASA93 planning rules against models trained on earlier projects."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline

from demo_nasa93_04_flow import TARGETS, load_customers, proposal_inputs


def report_staffing(later, inputs, outcomes, size_estimates, model_estimates):
    capability = inputs[["acap", "pcap"]].dropna().mean(axis=1)
    # Compare equal-sized shortlists drawn from the same size bands.
    bands = later.loc[capability.index, "Kloc+"].sort_values()
    forecast = (model_estimates - size_estimates).mean(axis=1)
    observed = outcomes / np.expm1(size_estimates).clip(lower=1)

    top_staff, advised = [], []
    for band in np.array_split(bands.index.to_numpy(), 3):
        slots = max(1, len(band) // 3)
        top_staff.extend(capability.loc[band].nlargest(slots).index)
        advised.extend(forecast.loc[band].nsmallest(slots).index)

    print("\nIs the advice better than picking the highest-rated staff?")
    print(f"Each rule shortlisted {len(advised)} of {len(bands)} later projects with "
          "staff ratings, taking the same number from each of three code-size bands.")
    print("The staffing rule favors the highest average analyst and programmer ratings. "
          "The model favors low effort and low expected defects equally, relative to "
          "what earlier projects of the same size would predict.")
    staff = observed.loc[top_staff].mean()
    model = observed.loc[advised].mean()
    for label, values in [("Highest-rated staff", staff), ("Model advice", model)]:
        effort, defects = values
        print(f"  {label} used {effort:.2f} times the size-based effort benchmark "
              f"and had {defects:.2f} times the expected-defect benchmark on average.")
    if (model < staff).all():
        print("Yes on both measures in this historical shortlist.")
    elif (model >= staff).all():
        print("No. The model improved neither measure in this historical shortlist.")
    else:
        better = "effort" if model.iloc[0] < staff.iloc[0] else "expected defects"
        print(f"The model improved {better} only in this historical shortlist.")
    print("The records show the teams each project actually had. They cannot tell us "
          "what would have happened if every project had been assigned top-rated staff. "
          "Defect counts are expert estimates of expected defects.")


def main():
    projects = load_customers("nasa93dem.csv").dropna(subset=["YearX", "Kloc+", *TARGETS])
    projects = projects.loc[projects["Kloc+"].gt(0) & projects[TARGETS].ge(0).all(axis=1)]
    size = np.log(projects[["Kloc+"]])
    inputs = proposal_inputs(projects).assign(log_size=size["Kloc+"])
    outcomes = np.log1p(projects[TARGETS])
    history = projects.index[projects["YearX"].le(1984)]
    later = projects.index[projects["YearX"].gt(1984)]

    baseline = LinearRegression().fit(size.loc[history], outcomes.loc[history])
    model = make_pipeline(SimpleImputer(strategy="median"), Ridge())
    model.fit(inputs.loc[history], outcomes.loc[history])

    actual = projects.loc[later, TARGETS[0]]
    errors = []
    print("Does the effort estimate beat using code size alone?")
    print(f"Both estimates use {len(history)} projects from 1984 or earlier and are "
          f"checked against recorded effort for the same {len(later)} later projects. "
          "Both use historical delivered code size as a stand-in for planned size.")
    size_estimates = pd.DataFrame(baseline.predict(size.loc[later]),
                                  index=later, columns=TARGETS)
    model_estimates = pd.DataFrame(model.predict(inputs.loc[later]),
                                   index=later, columns=TARGETS)
    for label, estimates in [("Code size alone", size_estimates),
                             ("Code size and project ratings", model_estimates)]:
        predicted = np.expm1(estimates[TARGETS[0]]).clip(lower=0)
        error = mean_absolute_error(actual, predicted)
        errors.append(error)
        print(f"  {label} was off by {error:,.1f} staff-months per project on average.")
    if errors[1] < errors[0]:
        print("Yes. Adding project ratings reduced the average error in this check.")
    else:
        print("No. Adding project ratings did not reduce the average error in this check.")

    report_staffing(projects.loc[later], inputs.loc[later], projects.loc[later, TARGETS],
                    size_estimates, model_estimates)


if __name__ == "__main__":
    main()
