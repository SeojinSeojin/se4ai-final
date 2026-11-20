"""Spot unusual records and effort in the NASA93 project archive."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import TheilSenRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.neighbors import NearestNeighbors


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
PEERS = 7
REVIEW_SIGMAS = 3
EFFORT_FACTOR = 2


def load_projects():
    projects = pd.read_csv(DATA, dtype=str).apply(lambda column: column.str.strip())
    projects = projects.replace({"?": np.nan, "": np.nan})
    for name in projects.columns:
        if name[0].isupper() and not name.endswith("X"):
            projects[name] = pd.to_numeric(projects[name], errors="coerce")
    return projects


def compare_projects(projects):
    log_size = np.log(projects[SIZE].to_numpy())
    log_effort = np.log(projects[EFFORT].to_numpy())
    rating_columns = [
        name for name in projects
        if name[0].islower() and not name.endswith(("X", "+", "-"))
        and projects[name].nunique() > 1
    ]
    # Two different ratings contribute one mismatch in squared distance.
    ratings = pd.get_dummies(projects[rating_columns], dummy_na=True, dtype=float)
    features = np.column_stack((
        log_size / np.log(2),
        ratings.to_numpy() / np.sqrt(2 * len(rating_columns)),
    ))
    size_residual = np.empty(len(projects))
    peer_estimate = np.empty(len(projects))
    for train, held_out in LeaveOneOut().split(features):
        i = held_out[0]
        trend = TheilSenRegressor(random_state=0).fit(
            log_size[train, None], log_effort[train]
        )
        size_residual[i] = log_effort[i] - trend.predict(log_size[held_out, None])[0]
        neighbors = NearestNeighbors(n_neighbors=PEERS).fit(features[train])
        peers = train[neighbors.kneighbors(features[held_out], return_distance=False)[0]]
        adjusted = log_effort[peers] + trend.coef_[0] * (log_size[i] - log_size[peers])
        peer_estimate[i] = np.exp(np.median(adjusted))
    return size_residual, peer_estimate


def main():
    archive = load_projects()
    valid = np.isfinite(archive[[SIZE, EFFORT]]).all(axis=1) & (
        archive[[SIZE, EFFORT]] > 0
    ).all(axis=1)
    projects = archive.loc[valid].copy()
    residual, projects["Peer effort"] = compare_projects(projects)
    projects["Peer ratio"] = projects[EFFORT] / projects["Peer effort"]

    print(f"NASA93 effort review | {len(projects)} of {len(archive)} projects compared")
    print("\n1. Records to check against the original project files")
    print("Flags include missing or invalid size or effort, and effort unusually high or")
    print("low for the recorded size. A flag can also reflect a real project difference.")
    for _, row in archive.loc[~valid].iterrows():
        print(f"  Project {row['idX']} has missing, invalid or nonpositive size or effort.")
    typical = np.median(residual)
    spread = 1.4826 * np.median(np.abs(residual - typical))
    deviation = np.abs(residual - typical)
    flagged = np.flatnonzero(deviation > REVIEW_SIGMAS * spread)
    for i in flagged[np.argsort(-deviation[flagged])]:
        row = projects.iloc[i]
        factor = np.exp(residual[i])
        print(f"  Project {row['idX']:>3} | {row[SIZE]:,.1f} thousand lines | "
              f"{row[EFFORT]:,.1f} staff-months | {factor:.2f}x the size-based expectation")
    if valid.all() and not len(flagged):
        print("  No records met the review rule.")
    print("  The size check uses a robust effort trend and flags deviations beyond")
    print("  three times the typical spread, measured on a log scale.")

    print("\n2. Projects that used far more or far less effort than similar projects")
    print("For each project, the benchmark is the middle effort of its seven closest")
    print("peers, adjusted for size. Peers are chosen by code size and project ratings.")
    print("Each benchmark excludes the project being scored.")
    for label, matches, ascending in (
        ("Far more effort (at least twice peer effort)", projects["Peer ratio"] >= EFFORT_FACTOR, False),
        ("Far less effort (at most half peer effort)", projects["Peer ratio"] <= 1 / EFFORT_FACTOR, True),
    ):
        print(f"\n  {label}")
        for _, row in projects.loc[matches].sort_values("Peer ratio", ascending=ascending).iterrows():
            print(f"    Project {row['idX']:>3} | {row[EFFORT]:,.1f} actual vs "
                  f"{row['Peer effort']:,.1f} peer staff-months | {row['Peer ratio']:.2f}x")
        if not matches.any():
            print("    No projects met this threshold.")


if __name__ == "__main__":
    main()
