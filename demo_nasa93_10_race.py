"""Compare effort forecasts and staffing scenarios on NASA93."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SIZE = "Kloc+"
OUTCOMES = ["Effort-", "Defects-"]
CAPABILITY = ["acap", "pcap"]
RATINGS = {rating: rank for rank, rating in enumerate(
    ["vl", "l", "n", "h", "vh", "xh"]
)}


def forecast_model(columns):
    numeric = [name for name in columns if name[0].isupper() or name in CAPABILITY]
    symbolic = [name for name in columns if name not in numeric]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         numeric),
        ("symbolic", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")),
         symbolic),
    ])
    return make_pipeline(preprocess, Ridge(alpha=10, solver="lsqr"))


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    for name in data:
        data[name] = data[name].str.strip().replace({"?": np.nan, "": np.nan})
        if name[0].isupper() and not name.endswith("X"):
            data[name] = pd.to_numeric(data[name])
    data = data.dropna(subset=OUTCOMES + ["idX"])
    columns = [SIZE] + [name for name in data if not name.endswith(("+", "-", "X"))]
    projects = data[columns].copy()
    groups = data["idX"]
    for name in CAPABILITY:
        projects[name] = projects[name].map(RATINGS).astype(float)
    projects[SIZE] = np.log(projects[SIZE].where(projects[SIZE] > 0))
    outcomes = data[OUTCOMES].to_numpy()
    log_outcomes = np.log1p(outcomes)
    folds = list(GroupKFold(n_splits=5).split(projects, groups=groups))

    baseline = make_pipeline(SimpleImputer(strategy="median"), LinearRegression())
    size_predictions = cross_val_predict(
        baseline, projects[[SIZE]], log_outcomes[:, 0], cv=folds
    )
    baseline_error = mean_absolute_error(
        outcomes[:, 0], np.maximum(0, np.expm1(size_predictions))
    )

    factual = np.empty_like(outcomes)
    high = np.empty_like(outcomes)
    top = np.empty_like(outcomes)
    supported = np.zeros(len(projects), dtype=bool)
    for train, test in folds:
        training = projects.iloc[train]
        held_out = projects.iloc[test]
        model = forecast_model(columns).fit(training, log_outcomes[train])
        factual[test] = np.maximum(0, np.expm1(model.predict(held_out)))
        high[test] = np.maximum(0, np.expm1(model.predict(
            held_out.assign(acap=RATINGS["h"], pcap=RATINGS["h"])
        )))
        top[test] = np.maximum(0, np.expm1(model.predict(
            held_out.assign(acap=RATINGS["vh"], pcap=RATINGS["vh"])
        )))
        # Only compare ratings in size ranges observed for both options in training.
        ranges = [
            training.loc[training[CAPABILITY].eq(RATINGS[rating]).all(axis=1), SIZE]
            for rating in ("h", "vh")
        ]
        if all(len(sizes.dropna()) >= 2 for sizes in ranges):
            lower = max(sizes.min() for sizes in ranges)
            upper = min(sizes.max() for sizes in ranges)
            supported[test] = held_out[SIZE].between(lower, upper).to_numpy()

    effort_error, defects_error = mean_absolute_error(
        outcomes, factual, multioutput="raw_values"
    )
    print("1. Does the effort estimate beat code size alone?")
    answer = ("Yes, on these projects." if effort_error < baseline_error else
              "No, on these projects." if effort_error > baseline_error else
              "The two estimates tied on these projects.")
    print(answer)
    print(f"Average absolute error: {baseline_error:,.1f} staff-months using size "
          f"alone, versus {effort_error:,.1f} using size and project ratings.")
    print(f"Both estimates used the same five holdout groups across {len(data)} "
          "records. Records with the same project ID stayed together.")

    print("\n2. Is selective staffing better than using top-rated people everywhere?")
    high_wins = (high < top).all(axis=1) & supported
    selective = np.where(high_wins[:, None], high, top)
    top_count = groups[projects[CAPABILITY].eq(RATINGS["vh"]).all(axis=1)].nunique()
    print("The historical data do not establish that selective staffing beats "
          "top-rated staffing.")
    print("Top-rated means very high analyst and programmer capability. The "
          "alternative uses high ratings for both, keeping size and other ratings fixed.")
    print(f"The model favors the high-rated option on both effort and defects in "
          f"{high_wins.sum()} of {supported.sum()} held-out records within the "
          "size range observed for both options in training.")
    if supported.any():
        savings = (top[supported] - selective[supported]).mean(axis=0)
        print(f"Across those records, selective staffing forecasts {savings[0]:,.1f} "
              f"fewer staff-months and {savings[1]:,.1f} fewer defects per record "
              "than always assigning top-rated staff.")
    print(f"Only {top_count} historical projects had very high ratings for both roles. "
          "Each project was observed under one staffing choice. The comparison "
          "uses forecasts to choose and score the staffing option, so it cannot verify savings.")
    print(f"On the staffing that actually occurred, the defect forecast missed by "
          f"{defects_error:,.0f} defects per record on average.")


if __name__ == "__main__":
    main()
