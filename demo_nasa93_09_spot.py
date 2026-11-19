"""Check NASA93 records and compare reported effort with similar projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
PEERS = 5
EFFORT_FACTOR = 3
OUTLIER_SCORE = 3.5


def read_projects():
    raw = pd.read_csv(DATA, dtype=str, keep_default_na=False).apply(
        lambda column: column.str.strip()
    ).replace({"?": np.nan, "": np.nan})
    projects = raw.copy()
    for column in projects:
        if column[0].isupper() and not column.endswith("X"):
            projects[column] = pd.to_numeric(raw[column], errors="coerce")
    return raw, projects


def check_records(raw, projects):
    print("1. Records to verify against the source")
    valid_size = np.isfinite(projects[SIZE]) & projects[SIZE].gt(0)
    flagged = set()
    for column, label, unit in [
        (SIZE, "size", "thousand lines of code"),
        (EFFORT, "effort", "staff-months"),
        (DEFECTS, "defects", "defects"),
    ]:
        values = projects[column]
        valid = np.isfinite(values) & (
            values.ge(0) if column == DEFECTS else values.gt(0)
        )
        for idx in projects.index[raw[column].notna() & ~valid]:
            flagged.add(idx)
            print(f"  Project {projects.at[idx, 'idX']}: invalid {label} "
                  f"({raw.at[idx, column]!r}).")

        if column == SIZE:
            continue
        sample = projects.loc[valid_size & valid]
        if len(sample) < 4:
            continue
        # log1p allows valid zero defect counts.
        transform, inverse = (np.log1p, np.expm1) if column == DEFECTS else (np.log, np.exp)
        logged = transform(sample[column].to_numpy())
        predicted = cross_val_predict(
            HuberRegressor(), np.log(sample[[SIZE]].to_numpy()),
            logged, cv=LeaveOneOut(),
        )
        residual = logged - predicted
        center = np.median(residual)
        spread = 1.4826 * np.median(np.abs(residual - center))
        if spread <= 0:
            continue
        scores = np.abs(residual - center) / spread
        for position in np.argsort(-scores):
            if scores[position] < OUTLIER_SCORE:
                break
            idx = sample.index[position]
            flagged.add(idx)
            row = sample.loc[idx]
            typical = max(0, inverse(predicted[position] + center))
            print(f"  Project {row['idX']}: {row[SIZE]:,.2f} thousand lines, "
                  f"reported {row[column]:,.1f} {unit} vs. about {typical:,.1f} "
                  f"for its size.")
    if not flagged:
        print("  No records met the data-check rules.")
    print("  The check flags invalid entries and unusually large size-based gaps.")
    print("  Verify the source entry and units before changing a value. "
          "Real project differences can also explain a flag.")


def compare_effort(projects):
    print("\n2. Projects that used far more or far less effort than similar projects")
    valid = (
        np.isfinite(projects[SIZE]) & projects[SIZE].gt(0)
        & np.isfinite(projects[EFFORT]) & projects[EFFORT].gt(0)
    )
    sample = projects.loc[valid].reset_index(drop=True)
    if len(sample) <= PEERS:
        print(f"  Too few projects have usable size and effort for {PEERS} peers.")
        return

    drivers = [
        name for name in sample
        if name[0].islower() and not name.endswith(("X", "+", "-"))
    ]
    ratings = OneHotEncoder(sparse_output=False).fit_transform(
        sample[drivers].fillna("missing")
    )
    # One rating mismatch contributes 1 to squared distance. Doubling size
    # contributes 4, so a close match in size carries extra weight.
    features = np.column_stack((2 * np.log2(sample[SIZE]), ratings / np.sqrt(2)))
    neighbors = NearestNeighbors(n_neighbors=PEERS).fit(features)
    peer_rows = neighbors.kneighbors(return_distance=False)
    effort = sample[EFFORT].to_numpy()
    typical = np.median(effort[peer_rows], axis=1)
    ratios = effort / typical

    print(f"  Compared {len(sample)} of {len(projects)} projects with {PEERS} peers each.")
    print("  Peers were chosen by code size and project ratings. A doubling in size")
    print("  counts as much as four rating differences. Missing ratings count as")
    print("  their own category. Each project is excluded from its own peer group.")
    print(f"  Listed projects used at least {EFFORT_FACTOR} times the peer median "
          f"or at most 1/{EFFORT_FACTOR} of it.")
    for heading, selected, order in [
        ("Far more effort", ratios >= EFFORT_FACTOR, np.argsort(-ratios)),
        ("Far less effort", ratios <= 1 / EFFORT_FACTOR, np.argsort(ratios)),
    ]:
        print(f"\n  {heading}")
        if not selected.any():
            print("    No projects met the threshold.")
        for idx in order[selected[order]]:
            peers = ", ".join(sample.iloc[peer_rows[idx]]["idX"])
            print(f"    Project {sample.at[idx, 'idX']}: {effort[idx]:,.1f} staff-months "
                  f"vs. {typical[idx]:,.1f} peer median ({ratios[idx]:.2f}x, "
                  f"peers {peers}).")
    print("\n  These comparisons use reported effort, including records flagged "
          "for verification.")


def main():
    raw, projects = read_projects()
    print(f"NASA93 review of {len(projects)} projects\n")
    check_records(raw, projects)
    compare_effort(projects)


if __name__ == "__main__":
    main()
