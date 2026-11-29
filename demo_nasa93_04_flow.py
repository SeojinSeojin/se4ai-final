"""Replay NASA93 proposals and monitor how estimates change as history grows."""

from collections import Counter, deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


OUTCOMES = ["Effort-", "Defects-"]
WARMUP = 25
PROBE_COUNT = 12
CHECK_EVERY = 5
CHECK_WINDOW = 3
TOLERANCE = 0.20


def read_projects():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str).apply(lambda column: column.str.strip())
    projects = projects.replace("?", np.nan)
    for name in projects:
        if name[0].isupper():
            projects[name] = pd.to_numeric(projects[name], errors="raise")
    # The year is only a proxy for arrival time. Keep file order within a year.
    return projects.sort_values("YearX", kind="stable", na_position="last")


def fit_estimator(history, inputs):
    numeric = [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if not name[0].isupper()]
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    estimator = make_pipeline(preprocessing, Ridge(alpha=10, solver="lsqr"))
    return estimator.fit(history[inputs], np.log1p(history[OUTCOMES]))


def decision(lower, upper, limits):
    if np.all(upper <= limits):
        return "APPROVE", "both ranges fit within their limits"
    exceeded = [label for label, low, limit in zip(("effort", "defects"), lower, limits)
                if low > limit]
    if exceeded:
        return "REJECT", " and ".join(exceeded) + " above the limit across the range"
    return "QUESTION", "a plausible outcome crosses a limit"


def main():
    projects = read_projects()
    inputs = [name for name in projects if not name.endswith("X") and name not in OUTCOMES]
    # Kloc+ is assumed to be proposed scope, available at intake.
    probes = projects.iloc[-PROBE_COUNT:][inputs]
    seed = projects.iloc[:WARMUP].dropna(subset=OUTCOMES)
    limits = seed[OUTCOMES].quantile(0.75).to_numpy()

    print("Proposal decisions for Morgan")
    print(f"Start with {len(seed)} completed projects. Review the rest by recorded year, "
          "using file order within each year.")
    print("Treat proposed size (thousands of lines of code) as scope. "
          "Estimate staff-months and total defects.")
    print(f"Working limits from the first projects' 75th percentiles are {limits[0]:,.1f} "
          f"staff-months and {limits[1]:,.0f} defects per proposal.")
    print("This replay assumes each project's results become available before the next proposal. "
          "Ranges use the 80th percentile of earlier forecast errors on a log scale.")

    # Seed the error history using predictions made before the corresponding outcome.
    errors = []
    for index in range(10, len(seed)):
        model = fit_estimator(seed.iloc[:index], inputs)
        row = seed.iloc[[index]]
        errors.append(np.abs(model.predict(row[inputs])[0] - np.log1p(row[OUTCOMES].to_numpy()[0])))

    checkpoints = deque(maxlen=CHECK_WINDOW)
    stability = []
    counts = Counter()
    for index in range(WARMUP, len(projects)):
        history = projects.iloc[:index].dropna(subset=OUTCOMES)
        model = fit_estimator(history, inputs)
        row = projects.iloc[[index]]
        estimate_log = model.predict(row[inputs])[0]
        margin = np.quantile(errors, 0.80, axis=0)
        estimate = np.maximum(0, np.expm1(estimate_log))
        lower = np.maximum(0, np.expm1(estimate_log - margin))
        upper = np.maximum(0, np.expm1(estimate_log + margin))
        verdict, reason = decision(lower, upper, limits)
        counts[verdict] += 1
        print(f"Project {row['idX'].iloc[0]:>2} | {verdict:<8} | "
              f"{estimate[0]:,.0f} staff-months ({lower[0]:,.0f}–{upper[0]:,.0f}), "
              f"{estimate[1]:,.0f} defects ({lower[1]:,.0f}–{upper[1]:,.0f}) | {reason}",
              flush=True)

        # Stop measuring before any of the fixed comparison projects enter training.
        count = len(history)
        if index <= len(projects) - PROBE_COUNT and count % CHECK_EVERY == 0:
            if not checkpoints or checkpoints[-1][0] != count:
                predictions = np.maximum(0, np.expm1(model.predict(probes)))
                checkpoints.append((count, predictions))
                if len(checkpoints) == CHECK_WINDOW:
                    values = np.stack([prediction for _, prediction in checkpoints])
                    drift = np.max(np.ptp(values, axis=0) / np.maximum(values.min(axis=0), 1))
                    stability.append((count, drift))

        actual = row[OUTCOMES].to_numpy()[0]
        if np.isfinite(actual).all():
            errors.append(np.abs(estimate_log - np.log1p(actual)))

    print("\nDecision totals — " + ", ".join(f"{counts[label]} {label.lower()}"
                                             for label in ("APPROVE", "QUESTION", "REJECT")))
    print("\nHow much completed history is enough?")
    print(f"Every {CHECK_EVERY} completed projects, compare both estimates for the same "
          f"{PROBE_COUNT} upcoming proposals. Call estimates stable when the largest change "
          f"across {CHECK_WINDOW} consecutive checks is at most {TOLERANCE:.0%} "
          "of the smallest estimate in that window, with a denominator of at least one.")
    if not stability:
        print("Too few checkpoints to assess stability.")
        return
    count, drift = stability[-1]
    # Find the start of the stable run that persisted through the last check.
    stable_since = None
    for checkpoint, change in stability:
        if change <= TOLERANCE:
            if stable_since is None:
                stable_since = checkpoint
        else:
            stable_since = None
    if stable_since is None:
        print(f"Keep collecting results. At the last check with {count} completed projects, "
              f"the largest change was {drift:.1%}.")
    else:
        print(f"Estimates met the stability rule from {stable_since} completed projects "
              f"through the last check at {count}, when the largest change was {drift:.1%}.")
    print("This measures how much estimates move as history grows. "
          "The proposal ranges show uncertainty about actual outcomes.")


if __name__ == "__main__":
    main()
