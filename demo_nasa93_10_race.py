"""Compare NASA93 effort estimates and staffing policies."""

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from demo_nasa93_01_remember import DATA, RATINGS
from demo_nasa93_08_fix import EDITABLE, FIELDS
from demo_nasa93_04_flow import OUTCOMES, SIZE, make_model


PEOPLE = EDITABLE[2:]
EFFORT, DEFECTS = OUTCOMES


def staffing_forecasts(model, history, proposals):
    profiles = history[PEOPLE].dropna().drop_duplicates()
    top = {field: max(profiles[field], key=list(RATINGS).index) for field in PEOPLE}
    top_forecast = model.predict(proposals.assign(**top))

    # Evaluate the same observed staffing profiles for each proposal.
    candidates = proposals.drop(columns=PEOPLE).merge(profiles, how="cross")
    forecasts = model.predict(candidates).reshape(len(proposals), len(profiles), len(OUTCOMES))
    scales = history[OUTCOMES].median().clip(lower=1).to_numpy()
    best = (forecasts / scales).mean(axis=2).argmin(axis=1)
    chosen = forecasts[np.arange(len(proposals)), best]
    top_seen = profiles.eq(pd.Series(top)).all(axis=1).any()
    return chosen, top_forecast, scales, top_seen


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    projects = projects.dropna(subset=["idX", SIZE, *OUTCOMES])
    projects = projects.loc[projects[SIZE].gt(0) & projects[EFFORT].gt(0)]
    errors, staffing, score_gaps, unsupported = [], [], [], 0
    splits = GroupKFold(n_splits=5).split(projects, groups=projects["idX"])
    for train, test in splits:
        history, held_out = projects.iloc[train], projects.iloc[test]
        proposals = held_out[FIELDS]
        model = make_model().fit(history[FIELDS], history[OUTCOMES])
        size_only = make_pipeline(
            FunctionTransformer(np.log),
            TransformedTargetRegressor(regressor=LinearRegression(), func=np.log, inverse_func=np.exp),
        ).fit(history[[SIZE]], history[EFFORT])
        errors.append(np.column_stack([
            held_out[EFFORT], size_only.predict(proposals[[SIZE]]), model.predict(proposals)[:, 0],
        ]))
        chosen, top, scales, top_seen = staffing_forecasts(model, history, proposals)
        staffing.append(np.stack([chosen, top], axis=1))
        score_gaps.extend(((chosen - top) / scales).mean(axis=1))
        unsupported += 1 - int(top_seen)

    actual, baseline, model = np.concatenate(errors).T
    baseline_error = mean_absolute_error(actual, baseline)
    model_error = mean_absolute_error(actual, model)
    print("Does the effort estimate beat using code size alone?")
    print(f"  Average miss across {len(projects)} held-out records "
          f"({projects['idX'].nunique()} project IDs, kept together in five test groups):")
    print(f"  Code size alone: {baseline_error:,.1f} staff-months. "
          f"Code size and project ratings: {model_error:,.1f} staff-months.")
    if model_error < baseline_error:
        print(f"  Yes. The estimate missed by {baseline_error - model_error:,.1f} fewer staff-months on average.")
    elif model_error > baseline_error:
        print(f"  No. The estimate missed by {model_error - baseline_error:,.1f} more staff-months on average.")
    else:
        print("  Both estimates had the same average miss.")
    print("  The size-only rule fits a curve from past projects. Delivered size stands in for planned size.")

    print("\nIs the staffing advice better than assigning top-rated people to every project?")
    print("  For each held-out project we kept scope, process and other requirements fixed.")
    print("  The top-rated rule uses the highest training rating for analyst and programmer")
    print("  capability, staff continuity, and application, platform, and tool experience.")
    print("  The advice picks a staffing profile seen in past projects, giving equal weight")
    print("  to staff-months and expected defects relative to their typical past values (medians).")
    for label, (effort, defects) in zip(
        ("Model's picks", "Top-rated people"), np.concatenate(staffing).mean(axis=0)
    ):
        print(f"  {label}: {effort:,.1f} staff-months and {defects:,.0f} expected defects per project.")
    gap = np.mean(score_gaps)
    verdict = "favor the advice" if gap < -1e-9 else "favor top-rated staffing" if gap > 1e-9 else "tie"
    print(f"  The forecasts {verdict} when both outcomes receive equal weight.")
    if unsupported:
        print(f"  The all-top combination was absent from the training records in {unsupported} of 5 rounds.")
    print("  Whether the advice actually beats top-rated staffing is unknown. These are forecasts")
    print("  for alternative assignments. The records give one outcome per assignment, and defect")
    print("  figures are estimates rather than counts from shipped software.")


if __name__ == "__main__":
    main()
