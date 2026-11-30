"""Compare NASA93 effort estimates and staffing rules on held-out projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
OUTCOMES = ["Effort-", "Defects-"]
CAPABILITY = ["acap", "pcap"]
TOP = ("vh", "vh")


def load_projects():
    projects = pd.read_csv(DATA, dtype=str, skipinitialspace=True)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects


def estimator(features, regression):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    preprocess = ColumnTransformer([
        ("size", make_pipeline(SimpleImputer(strategy="median"),
                               FunctionTransformer(np.log1p)), numeric),
        ("ratings", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    return TransformedTargetRegressor(
        regressor=make_pipeline(preprocess, regression),
        func=np.log1p,
        inverse_func=np.expm1,
    )


def staffing_scenarios(model, train_x, train_y, test_x):
    # Compare only capability pairs that occurred together in the training projects.
    profiles = list(train_x[CAPABILITY].dropna().drop_duplicates()
                    .sort_values(CAPABILITY).itertuples(index=False, name=None))
    if TOP not in profiles:
        return None

    scenarios = []
    for profile in profiles:
        staffed = test_x.assign(**dict(zip(CAPABILITY, profile)))
        scenarios.append(np.maximum(model.predict(staffed), 0))
    predictions = np.stack(scenarios, axis=1)
    # Equal weight to one typical project's effort and one typical defect count.
    scales = train_y.median().clip(lower=1).to_numpy()
    best = (predictions / scales).sum(axis=2).argmin(axis=1)
    observed = test_x[CAPABILITY].to_numpy()
    recommended = np.asarray(profiles)[best]
    return pd.DataFrame({
        "advice_effort": predictions[np.arange(len(best)), best, 0],
        "advice_defects": predictions[np.arange(len(best)), best, 1],
        "top_effort": predictions[:, profiles.index(TOP), 0],
        "top_defects": predictions[:, profiles.index(TOP), 1],
        "same_rule": (recommended == TOP).all(axis=1),
        "advice_match": (observed == recommended).all(axis=1),
        "top_match": (observed == TOP).all(axis=1),
    }, index=test_x.index)


def main():
    projects = load_projects().dropna(subset=OUTCOMES)
    # Kloc is the size estimate supplied to both rules. It is held fixed in staffing scenarios.
    features = [name for name in projects if not name.endswith(("X", "+", "-"))]
    x = projects[[SIZE, *features]]
    y = projects[OUTCOMES]
    context = x.drop(columns=CAPABILITY)
    groups = pd.util.hash_pandas_object(context, index=False)

    errors = []
    staffing = []
    for train, test in GroupKFold(n_splits=5).split(x, groups=groups):
        train_x, test_x = x.iloc[train], x.iloc[test]
        train_y, test_y = y.iloc[train], y.iloc[test]
        size_model = estimator([SIZE], LinearRegression()).fit(train_x, train_y["Effort-"])
        full_model = estimator(x.columns, Ridge(alpha=10)).fit(train_x, train_y)
        size_error = np.abs(size_model.predict(test_x) - test_y["Effort-"])
        full_error = np.abs(np.maximum(full_model.predict(test_x), 0) - test_y)
        errors.append(full_error.assign(size_only=size_error))
        scenarios = staffing_scenarios(full_model, train_x, train_y, test_x)
        if scenarios is not None:
            staffing.append(scenarios)

    error = pd.concat(errors)
    baseline = error["size_only"].mean()
    estimate = error["Effort-"].mean()
    print("1. Does using project ratings beat estimating from code size alone?")
    print(f"   {'Yes' if estimate < baseline else 'No'} on average across "
          f"{len(error)} held-out projects.")
    print(f"   Average absolute error was {baseline:,.1f} staff-months with size alone "
          f"and {estimate:,.1f} with size and project ratings.")
    print(f"   Median absolute error was {error['size_only'].median():,.1f} and "
          f"{error['Effort-'].median():,.1f} staff-months, respectively.")
    print(f"   The ratings model was closer on {(error['Effort-'] < error['size_only']).sum()} "
          f"of {len(error)} projects. Both rules use the recorded size as the planning estimate.")
    print("   Five folds kept identical project contexts together, with all models fitted "
          "using training projects only.")

    print("\n2. Is the staffing advice better than always assigning top-rated people?")
    top_count = (x[CAPABILITY] == TOP).all(axis=1).sum()
    print(f"   The historical data cannot establish a staffing win. Only {top_count} of "
          f"{len(x)} projects had both analyst and programmer capability rated very high.")
    if not staffing:
        print("   No fold had the top-rated pair in training, so no comparison was scored.")
        return
    race = pd.concat(staffing)
    print(f"   For {len(race)} held-out projects, the model compared that rule with choosing "
          "a historically observed capability pair for each project.")
    print("   The advice gives equal weight to saving a typical project's staff-months "
          "and avoiding a typical project's defect count.")
    print(f"   Predicted averages for advice versus always-top were "
          f"{race['advice_effort'].mean():,.1f} vs {race['top_effort'].mean():,.1f} staff-months "
          f"and {race['advice_defects'].mean():,.0f} vs {race['top_defects'].mean():,.0f} defects.")
    print(f"   The rules chose the same pair on {race['same_rule'].sum()} projects. Actual "
          f"staffing matched the advice on {race['advice_match'].sum()} and always-top on "
          f"{race['top_match'].sum()} of the scored projects.")
    print(f"   With actual staffing ratings, the model missed the observed defect count by "
          f"{error['Defects-'].mean():,.0f} defects on average.")
    print("   Use the staffing estimates to compare scenarios. Each project records only "
          "one staffing choice, and differences in project assignment can affect the results.")


if __name__ == "__main__":
    main()
