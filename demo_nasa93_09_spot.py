"""Screen NASA93 records and compare effort with similar past projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, RobustScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
PEERS = 7
EFFORT_FACTOR = 2
REVIEW_SCORE = 3.5
REVIEW_FACTOR = 3


def read_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    projects = projects.apply(lambda column: column.str.strip()).replace("?", np.nan)
    for name in projects:
        if name[0].isupper() and not name.endswith("X"):
            projects[name] = pd.to_numeric(projects[name], errors="coerce")
    return projects


def peer_baselines(projects, log_size, log_effort):
    # Size is useful for matching even though MOOT marks it as a goal.
    # Effort and defects are outcomes and cannot influence peer selection.
    drivers = [name for name in projects if not name.endswith(("X", "+", "-"))]
    inputs = projects[drivers].assign(log_size=log_size)
    numeric = [name for name in drivers if name[0].isupper()]
    symbolic = [name for name in drivers if not name[0].isupper()]
    encoding = ColumnTransformer(
        [
            ("size", "passthrough", ["log_size"]),
            ("numeric", SimpleImputer(strategy="median"), numeric),
            ("symbolic", OneHotEncoder(), symbolic),
        ],
        transformer_weights={
            "size": 1.0,
            "numeric": 1 / max(1, len(numeric)),
            # A categorical mismatch changes two one-hot entries.
            "symbolic": 1 / max(1, 2 * len(symbolic)),
        },
    )
    if numeric:
        inputs[numeric] = RobustScaler().fit_transform(inputs[numeric])
    features = encoding.fit_transform(inputs)
    model = NearestNeighbors(n_neighbors=PEERS, metric="manhattan").fit(features)
    # With no query matrix, sklearn excludes each training row from its own peers.
    peers = model.kneighbors(return_distance=False)
    # Compare staff-months per KLOC, then express the baseline at the target size.
    return log_size + np.median((log_effort - log_size)[peers], axis=1)


def size_review_scores(log_size, log_effort):
    residuals = []
    for index in range(len(log_size)):
        other = np.arange(len(log_size)) != index
        model = HuberRegressor().fit(log_size[other, None], log_effort[other])
        expected = model.predict(log_size[index:index + 1, None])[0]
        residuals.append(log_effort[index] - expected)
    residuals = np.asarray(residuals)
    center = np.median(residuals)
    scale = 1.4826 * np.median(np.abs(residuals - center))
    return (residuals - center) / max(scale, np.finfo(float).eps)


def main():
    projects = read_projects()
    usable = projects[[SIZE, EFFORT]].gt(0).all(axis=1)
    print("NASA93 project effort review")
    print(f"{usable.sum()} of {len(projects)} records have positive size and effort.")
    if (~usable).any():
        ids = ", ".join(projects.loc[~usable, "idX"].fillna("(missing ID)"))
        print(f"Check missing, invalid, or nonpositive size or effort on project IDs {ids}.")
    if usable.sum() <= PEERS:
        print(f"At least {PEERS + 1} usable records are needed for these comparisons.")
        return

    comparable = projects.loc[usable].copy()
    log_size = np.log(comparable[SIZE].to_numpy())
    log_effort = np.log(comparable[EFFORT].to_numpy())
    baseline = peer_baselines(comparable, log_size, log_effort)
    comparable["Peer effort"] = np.exp(baseline)
    comparable["Effort ratio"] = np.exp(log_effort - baseline)
    comparable["Size score"] = size_review_scores(log_size, log_effort)

    def show(rows):
        if rows.empty:
            print("  No projects met this threshold.")
        for _, row in rows.iterrows():
            print(
                f"  Project {row['idX']} | {row[SIZE]:g} KLOC | "
                f"{row[EFFORT]:,.1f} staff-months recorded | "
                f"{row['Peer effort']:,.1f} expected from peers | "
                f"{row['Effort ratio']:.2f}x expected"
            )

    print("\n1. Possible data-entry errors to check against the original records")
    print("A flag requires unusual effort for the project's size across the dataset")
    print(f"and at least a {REVIEW_FACTOR}x difference from peers in the same direction.")
    ratio = comparable["Effort ratio"]
    score = comparable["Size score"]
    suspects = comparable.loc[
        ((score >= REVIEW_SCORE) & (ratio >= REVIEW_FACTOR))
        | ((score <= -REVIEW_SCORE) & (ratio <= 1 / REVIEW_FACTOR))
    ]
    show(suspects.sort_values("Size score", key=abs, ascending=False))
    if not suspects.empty:
        print("Check the recorded size, effort, and units. These are leads for review.")

    print("\n2. Projects that used much more or much less effort than similar projects")
    print(f"Each baseline uses the median staff-months per KLOC of {PEERS} other")
    print("projects matched on size and project ratings, scaled to the project's size.")
    print("KLOC means thousands of lines of code.")
    print(f"\nUsed at least {EFFORT_FACTOR}x the expected effort")
    show(comparable.loc[ratio >= EFFORT_FACTOR].sort_values("Effort ratio", ascending=False))
    print(f"\nUsed at most {1 / EFFORT_FACTOR:g}x the expected effort")
    show(comparable.loc[ratio <= 1 / EFFORT_FACTOR].sort_values("Effort ratio"))


if __name__ == "__main__":
    main()
