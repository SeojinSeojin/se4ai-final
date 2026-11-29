"""Compare software effort estimates and project screening rules on NASA93."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
OUTCOMES = ["Effort-", "Defects-"]
CAPABILITY = ["acap", "pcap"]
RATING = {label: rank for rank, label in enumerate(("vl", "l", "n", "h", "vh", "xh"))}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    projects.columns = projects.columns.str.strip()
    projects = projects.loc[:, ~projects.columns.str.endswith("X")].copy()
    for name in projects:
        values = projects[name].str.strip().replace(["?", ""], np.nan)
        projects[name] = pd.to_numeric(values, errors="coerce") if name[0].isupper() else values
    return projects.dropna(subset=[SIZE]).loc[lambda rows: rows[SIZE] > 0].reset_index(drop=True)


def predict_outcome(inputs, actual, train, test, outcome, model):
    # Each outcome uses all its available training labels. Zero defects are valid.
    valid = actual[outcome].notna() & (actual[outcome] >= 0)
    if outcome == "Effort-":
        valid &= actual[outcome] > 0
    train = train[valid.iloc[train].to_numpy()]
    offset = int(outcome == "Defects-")
    target = np.log(actual.loc[train, outcome] + offset)
    size_only = LinearRegression().fit(inputs.loc[train, [SIZE]], target)
    model.fit(inputs.iloc[train], target)
    return size_only.predict(inputs.loc[test, [SIZE]]), model.predict(inputs.iloc[test])


def evaluate(projects):
    features = [name for name in projects if not name.endswith(("+", "-"))]
    inputs = projects[[SIZE, *features]].copy()
    inputs[SIZE] = np.log(inputs[SIZE])
    symbolic = [name for name in inputs if name[0].islower()]
    numeric = [name for name in inputs if name[0].isupper()]
    preparation = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("ratings", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                  OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    model = make_pipeline(preparation, Ridge(alpha=2, solver="lsqr"))
    # Keep projects with identical ratings together, even if their sizes differ.
    groups = pd.util.hash_pandas_object(projects[features], index=False)
    staff_rank = projects[CAPABILITY].apply(lambda column: column.map(RATING)).mean(
        axis=1, skipna=False
    )
    effort_results = []
    shortlist = {"Capability ratings": [], "Project model": []}
    for train, test in GroupKFold(n_splits=5).split(inputs, groups=groups):
        references, estimates = zip(*[
            predict_outcome(inputs, projects, train, test, outcome, model)
            for outcome in OUTCOMES
        ])
        reference = np.column_stack(references)
        estimate = np.column_stack(estimates)
        observed = projects.loc[test, OUTCOMES].to_numpy(float)
        effort_known = observed[:, 0] > 0
        effort_results.append(np.column_stack([
            observed[:, 0], np.exp(reference[:, 0]), np.exp(estimate[:, 0])
        ])[effort_known])

        ratings = staff_rank.iloc[test].to_numpy()
        eligible = effort_known & (observed[:, 1] >= 0) & np.isfinite(ratings)
        count = int(eligible.sum()) // 4
        # Log ratios give proportional effort and defect changes equal weight.
        actual_gap = np.log(observed[eligible] + [0, 1]) - reference[eligible]
        predicted_score = (estimate[eligible] - reference[eligible]).mean(axis=1)
        for rule, score in zip(shortlist, (-ratings[eligible], predicted_score)):
            order = np.argsort(score, kind="stable")[:count]
            shortlist[rule].extend(actual_gap[order])
    return np.concatenate(effort_results), shortlist


def verdict(candidate, baseline):
    if np.isclose(candidate, baseline):
        return "They tied"
    return "Yes" if candidate < baseline else "No"


def main():
    projects = load_projects()
    effort, shortlist = evaluate(projects)
    print(f"NASA software budget review | {len(projects)} projects with recorded code size")
    print("Five held-out groups. Each prediction comes from a model fitted on the other groups.")

    actual, size_only, model = effort.T
    size_mae = np.abs(actual - size_only).mean()
    model_mae = np.abs(actual - model).mean()
    print(f"\n1. Does the project model beat estimating from code size alone? "
          f"{verdict(model_mae, size_mae)}.")
    print(f"   Over {len(actual)} projects, the average budget miss was "
          f"{size_mae:,.1f} staff-months using size alone")
    print(f"   and {model_mae:,.1f} staff-months using size and project ratings.")
    print("   Both estimates used the recorded code size. Errors in planned size could add to these misses.")

    print("\n2. Does the model beat picking the highest-rated people?")
    print("   Each rule shortlisted the same number of historical projects per group,")
    print("   about one quarter. The staffing rule used average analyst and programmer")
    print("   capability, with ties kept in file order. The model gave equal weight")
    print("   to predicted proportional reductions in effort and defects for the size.")
    scores = {}
    for rule, gaps in shortlist.items():
        gaps = np.asarray(gaps)
        effort_ratio, defect_ratio = np.exp(gaps.mean(axis=0))
        scores[rule] = gaps.mean()
        print(f"   {rule} ({len(gaps)} projects) averaged {effort_ratio:.0%} of expected effort "
              f"and {defect_ratio:.0%} of expected defects.")
    print(f"   {verdict(scores['Project model'], scores['Capability ratings'])} "
          "on the combined historical score. Lower is better.")
    print("   Expectations came from size alone. The averages are geometric, and the")
    print("   defect comparison uses count plus one so projects with zero defects can count.")
    print("   These records show one staffing arrangement per project. Whether assigning")
    print("   top-rated staff to every project would improve outcomes remains unknown.")


if __name__ == "__main__":
    main()
