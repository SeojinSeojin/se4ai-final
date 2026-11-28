"""Screen NASA93 records and compare reported effort with similar projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
PEER_COUNT = 5
EFFORT_FACTOR = 2.0


def read_projects():
    projects = pd.read_csv(DATA, dtype=str, skipinitialspace=True)
    for column in projects:
        values = projects[column].str.strip().replace({"?": np.nan, "": np.nan})
        projects[column] = (
            pd.to_numeric(values, errors="coerce") if column[0].isupper() else values
        )
    return projects


def screen_records(projects):
    print("1. Records to check for possible data-entry errors")
    usable = pd.Series(True, index=projects.index)
    duplicate_ids = projects["idX"].notna() & projects["idX"].duplicated(keep=False)
    found = duplicate_ids.any()
    for project_id, rows in projects.loc[duplicate_ids].groupby("idX"):
        lines = ", ".join(str(index + 2) for index in rows.index)
        print(f"  Project ID {project_id} appears on CSV lines {lines}. Check both entries.")
    for column, label, allow_zero in (
        (SIZE, "code size", False),
        (EFFORT, "staff-months", False),
        (DEFECTS, "defect count", True),
    ):
        values = projects[column]
        invalid = ~np.isfinite(values) | (values < 0 if allow_zero else values <= 0)
        for project_id, value in zip(projects.loc[invalid, "idX"], values[invalid]):
            detail = "missing or unreadable" if pd.isna(value) else f"{value:g}"
            print(f"  Project {project_id}: check {label} ({detail}).")
            found = True
        if column in (SIZE, EFFORT):
            usable &= ~invalid

    valid = projects.loc[usable].copy()
    if len(valid) >= 5:
        rate = valid[EFFORT] / valid[SIZE]
        log_rate = np.log(rate)
        center = log_rate.median()
        spread = 1.4826 * (log_rate - center).abs().median()
        unusual = (log_rate - center).abs() > 3.5 * spread
        for _, project in valid.loc[unusual].iterrows():
            print(
                f"  Project {project['idX']}: {project[EFFORT]:,.1f} staff-months "
                f"for {project[SIZE]:,.2f} thousand lines "
                f"({project[EFFORT] / project[SIZE]:,.1f} staff-months per thousand "
                f"lines; dataset median {rate.median():,.1f})."
            )
            found = True

    if not found:
        print("  No records crossed the data-entry screening thresholds.")
    print("  Check flagged values against the original records before correcting them.")
    return valid


def compare_effort(projects):
    print("\n2. Projects using far more or far less effort than similar projects")
    if len(projects) < 2:
        print("  Too few projects with usable size and effort to compare.")
        return

    ratings = [
        name for name in projects
        if name[0].islower() and not name.endswith(("X", "+", "-"))
    ]
    encoded = OneHotEncoder(sparse_output=False).fit_transform(
        projects[ratings].fillna("missing")
    )
    # In squared Euclidean distance, doubling size counts as one rating mismatch.
    features = np.column_stack((np.log2(projects[SIZE]), encoded / np.sqrt(2)))
    ids = projects["idX"].fillna("").to_numpy()
    neighbors = NearestNeighbors(n_neighbors=len(projects) - 1).fit(features)
    # A training-set query excludes the row itself. Also exclude matching IDs.
    candidates = neighbors.kneighbors(return_distance=False)
    peers = [
        row[(ids[row] != ids[i]) | (ids[i] == "")][:PEER_COUNT]
        for i, row in enumerate(candidates)
    ]
    effort = projects[EFFORT].to_numpy()
    typical = np.array([np.median(effort[row]) if len(row) else np.nan for row in peers])
    ratios = effort / typical
    labels = [
        f"{project_id or 'unknown'} (CSV line {index + 2})"
        if not project_id or (ids == project_id).sum() > 1 else project_id
        for index, project_id in zip(projects.index, ids)
    ]

    print(f"  Compared with the median of up to {PEER_COUNT} closest other projects by")
    print("  code size and project ratings. A doubling in size counts as one")
    print("  rating mismatch. The cutoff is at least twice or at most half peer effort.")
    print("  Peer gaps describe reported effort and can also reflect data-entry errors.")
    for label, positions in (
        ("Far more effort", np.flatnonzero(ratios >= EFFORT_FACTOR)),
        ("Far less effort", np.flatnonzero(ratios <= 1 / EFFORT_FACTOR)),
    ):
        print(f"\n  {label}")
        if not len(positions):
            print("    No projects crossed the cutoff.")
        for i in sorted(positions, key=lambda i: -abs(np.log(ratios[i]))):
            peer_ids = ", ".join(labels[j] for j in peers[i])
            print(
                f"    Project {labels[i]}: {effort[i]:,.1f} staff-months vs "
                f"{typical[i]:,.1f} for peers ({ratios[i]:.2f}x; peers {peer_ids})."
            )


if __name__ == "__main__":
    compare_effort(screen_records(read_projects()))
