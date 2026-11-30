"""Compare NASA software effort estimates and staffing options."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
OUTCOMES = [EFFORT, DEFECTS]
CAPABILITY = ["acap", "pcap"]
STAFFING = [*CAPABILITY, "apex", "plex", "ltex"]
RATINGS = {rating: level for level, rating in enumerate(
    ("vl", "l", "n", "h", "vh", "xh")
)}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    for column in projects:
        values = projects[column].str.strip().replace({"?": np.nan, "": np.nan})
        projects[column] = pd.to_numeric(values) if column[0].isupper() else values
    return projects.dropna(subset=[SIZE, *OUTCOMES]).reset_index(drop=True)


def as_units(log_predictions):
    return np.expm1(log_predictions).clip(min=0)


def staffing_options(model, history, project):
    # Use intact combinations from past projects so both policies have the
    # same pool of historically observed capability and experience profiles.
    profiles = history[STAFFING].dropna().drop_duplicates().reset_index(drop=True)
    top = profiles[CAPABILITY].eq(profiles[CAPABILITY].max()).all(axis=1)
    if not top.any():
        return None

    scenarios = pd.concat([project] * len(profiles), ignore_index=True)
    scenarios[STAFFING] = profiles
    predictions = as_units(model.predict(scenarios))
    # Give equal weight to proportional changes in effort and defects.
    scores = np.log1p(predictions).mean(axis=1)
    top_index = np.where(top, scores, np.inf).argmin()
    return predictions[top_index], predictions[scores.argmin()]


def main():
    projects = load_projects()
    features = projects.drop(columns=[
        column for column in projects if column.endswith("X") or column in OUTCOMES
    ]).copy()
    for column in features:
        if not column[0].isupper():
            features[column] = features[column].map(RATINGS)
    features[SIZE] = np.log1p(features[SIZE])
    targets = np.log1p(projects[OUTCOMES])

    size_predictions, full_predictions, staffing = [], [], []
    for train, test in LeaveOneOut().split(features):
        history, project = features.iloc[train], features.iloc[test]
        size_model = LinearRegression().fit(history[[SIZE]], targets.iloc[train][EFFORT])
        model = make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=5))
        model.fit(history, targets.iloc[train])

        size_predictions.append(as_units(size_model.predict(project[[SIZE]]))[0])
        full_predictions.append(as_units(model.predict(project))[0])
        options = staffing_options(model, history, project)
        if options is not None:
            staffing.append(options)

    actual = projects[OUTCOMES].to_numpy()
    size_error = np.abs(actual[:, 0] - size_predictions)
    full_error = np.abs(actual - full_predictions)
    size_mae, effort_mae = size_error.mean(), full_error[:, 0].mean()

    print("1. Does the effort estimate beat code size alone?")
    print(f"Each of the {len(projects)} projects was predicted using only the other projects.")
    print("The size-only rule learns how effort scales with thousands of lines of code.")
    print("Both estimates assume the recorded code size is available at planning time.")
    print(f"Average miss with size alone       {size_mae:,.1f} staff-months")
    print(f"Average miss with project ratings  {effort_mae:,.1f} staff-months")
    if effort_mae < size_mae:
        print(f"Yes. The ratings model cut the average miss by "
              f"{size_mae - effort_mae:,.1f} staff-months.")
    else:
        print("No. Code size alone had an equal or smaller average miss.")
    print(f"The ratings model was closer on {(full_error[:, 0] < size_error).sum()} projects.")

    print("\n2. Is the staffing advice better than always using top-rated people?")
    if not staffing:
        print("The archive has no jointly observed top-rated analyst and programmer profile "
              "available for this comparison.")
        return
    top, advised = np.asarray(staffing).transpose(1, 0, 2)
    print(f"We compared both policies on {len(staffing)} held-out projects at the same "
          "code size and with the same nonstaffing ratings.")
    print("The top-rated policy requires the highest observed analyst and programmer ratings. "
          "Both policies choose from past teams' capability and experience profiles, "
          "giving equal weight to proportional changes in effort and defects.")
    print(f"{'Staffing policy':26} {'Staff-months/project':>21} {'Defects/project':>17}")
    for label, predictions in [("Top-rated capability", top), ("Model-selected team", advised)]:
        effort, defects = predictions.mean(axis=0)
        print(f"{label:26} {effort:21,.1f} {defects:17,.1f}")

    changes = advised - top
    effort_change, defect_change = changes.mean(axis=0)
    print(f"On average, the advice changes projected effort by {effort_change:+,.1f} "
          f"staff-months and projected defects by {defect_change:+,.1f} per project.")
    lower_both = (changes < -1e-8).all(axis=1).sum()
    print(f"The model projected lower effort and fewer defects together on "
          f"{lower_both} of {len(staffing)} projects.")
    print(f"Its defect forecasts missed by {full_error[:, 1].mean():,.1f} defects on average "
          "for the teams that actually staffed the projects.")
    print("Whether the advice works better in practice is unknown. The model scores "
          "its own choices, and the archive records one staffing plan per project. "
          "The comparison estimates what might happen with different teams.")


if __name__ == "__main__":
    main()
