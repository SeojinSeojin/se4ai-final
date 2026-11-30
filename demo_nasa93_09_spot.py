"""Screen NASA93 records and compare effort with similar projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
AUDIT_LIMIT = 3.5
PEER_LIMIT = 5
MIN_PEERS = 3
EFFORT_FACTOR = 2


def load_projects():
    # Strip padding before interpreting MOOT's missing marker or column types.
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        if name[0].isupper() and not name.endswith("X"):
            values = pd.to_numeric(values, errors="coerce")
        projects[name] = values
    return projects


def audit_records(projects):
    print("\n1. Records to check against the original logs")
    print("Checks for invalid values and unusually high or low effort or defects"
          " for the amount of code.")
    reasons = {}
    measures = {SIZE: "code size", EFFORT: "effort", DEFECTS: "defects"}
    for column, label in measures.items():
        values = projects[column]
        invalid = ~np.isfinite(values) | (
            (values < 0) if column == DEFECTS else (values <= 0)
        )
        for index in projects.index[invalid]:
            reasons.setdefault(index, []).append(f"missing or invalid {label}")

    for column, unit in [(EFFORT, "staff-months"), (DEFECTS, "defects")]:
        size, outcome = projects[SIZE], projects[column]
        valid = np.isfinite(size) & (size > 0) & np.isfinite(outcome)
        valid &= (outcome >= 0) if column == DEFECTS else (outcome > 0)
        if valid.sum() < 5:
            continue

        # Add one only for defect counts, which can legitimately be zero.
        offset = int(column == DEFECTS)
        log_size = np.log(size[valid].to_numpy()).reshape(-1, 1)
        logged = np.log(outcome[valid].to_numpy() + offset)
        expected = cross_val_predict(HuberRegressor(), log_size, logged, cv=LeaveOneOut())
        errors = logged - expected
        center = np.median(errors)
        spread = 1.4826 * np.median(np.abs(errors - center))
        for index, error, prediction in zip(size[valid].index, errors, expected):
            if abs(error - center) > max(AUDIT_LIMIT * spread, np.log(2)):
                typical = max(0, np.exp(prediction + center) - offset)
                reasons.setdefault(index, []).append(
                    f"{outcome[index]:,.1f} {unit} recorded, about {typical:,.1f}"
                    f" typical at {size[index]:g} thousand lines of code"
                )

    for index in sorted(reasons):
        print(f"  Project {projects.at[index, 'idX']} | " + " | ".join(reasons[index]))
    print(f"Flagged {len(reasons)} of {len(projects)} records. Check units and source logs"
          " before treating an unusual value as a typo.")
    return reasons


def compare_effort(projects, audit_flags):
    print("\n2. Projects that used much more or less effort than similar projects")
    print("Each benchmark uses the median staff-months per thousand lines of code"
          " among up to five peers, scaled to the project's size.")
    print("Peers are within a factor of two in size and ranked by size and"
          " project ratings. A comparison needs at least three peers.")

    valid = np.isfinite(projects[[SIZE, EFFORT]]).all(axis=1)
    valid &= (projects[[SIZE, EFFORT]] > 0).all(axis=1)
    usable = projects.loc[valid]
    ratings = [
        name for name in projects
        if name[0].islower() and not name.endswith(("X", "+", "-"))
    ]
    sizes = usable[SIZE].to_numpy()
    efforts = usable[EFFORT].to_numpy()
    log_sizes = np.log2(sizes)
    comparisons = []
    if len(usable) > MIN_PEERS:
        encoded = OneHotEncoder(sparse_output=False).fit_transform(
            usable[ratings].fillna("missing")
        )
        # A single rating mismatch contributes 0.5 to squared distance.
        features = np.column_stack((log_sizes, encoded / 2))
        neighbors = NearestNeighbors(algorithm="brute").fit(features)
        for position, candidates in enumerate(
            neighbors.kneighbors(n_neighbors=len(usable) - 1, return_distance=False)
        ):
            peers = candidates[np.abs(log_sizes[candidates] - log_sizes[position]) <= 1]
            peers = peers[:PEER_LIMIT]
            if len(peers) < MIN_PEERS:
                continue
            benchmark = sizes[position] * np.median(efforts[peers] / sizes[peers])
            comparisons.append((efforts[position] / benchmark, position, benchmark, peers))

    for heading, rows in [
        ("At least twice the peer benchmark", sorted(
            (row for row in comparisons if row[0] >= EFFORT_FACTOR),
            key=lambda row: -row[0],
        )),
        ("At most half the peer benchmark", sorted(
            (row for row in comparisons if row[0] <= 1 / EFFORT_FACTOR),
            key=lambda row: row[0],
        )),
    ]:
        print(f"\n{heading}")
        if not rows:
            print("  None.")
        for ratio, position, benchmark, peers in rows:
            project = usable.iloc[position]
            peer_ids = ", ".join(usable.iloc[peers]["idX"])
            review = " | check source record" if project.name in audit_flags else ""
            print(f"  Project {project['idX']} | {efforts[position]:,.1f} staff-months"
                  f" vs {benchmark:,.1f} benchmark ({ratio:.2f}x)"
                  f" | peer projects {peer_ids}{review}")

    print(f"\nCompared {len(comparisons)} of {len(projects)} projects."
          f" {len(projects) - len(usable)} lacked valid size or effort and"
          f" {len(usable) - len(comparisons)} had too few peers.")


def main():
    projects = load_projects()
    print(f"NASA93 effort review | {len(projects)} projects")
    audit_flags = audit_records(projects)
    compare_effort(projects, audit_flags)


if __name__ == "__main__":
    main()
