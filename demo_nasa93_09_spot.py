"""Screen NASA93 records and compare reported effort with similar projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import TheilSenRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
LABELS = {SIZE: "thousand lines of code", EFFORT: "staff-months", DEFECTS: "defects"}
PEER_COUNT = 5


def load_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        if name[0].isupper() and not name.endswith("X"):
            values = pd.to_numeric(values, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
        projects[name] = values
    duplicate_ids = projects["idX"].duplicated(keep=False) & projects["idX"].notna()
    labels = projects["idX"].copy()
    for i in projects.index[duplicate_ids | labels.isna()]:
        project_id = labels[i] if pd.notna(labels[i]) else "unknown ID"
        labels[i] = f"{project_id} (CSV row {i + 2})"
    return projects.set_index(labels), labels[duplicate_ids].tolist()


def screen_records(projects, duplicate_labels):
    print("1. Records to check against the original logs")
    print("Review unusually high or low effort or defect counts for the recorded code size.")
    print("Each size-based baseline leaves that project out. A flag calls for a source check.")
    flags = []
    if duplicate_labels:
        flags.append(f"  Repeated project ID: {', '.join(duplicate_labels)}.")
    for project, row in projects.iterrows():
        for name in LABELS:
            value = row[name]
            if pd.isna(value):
                flags.append(f"  Project {project}: {LABELS[name]} missing or unreadable.")
            elif value < 0 or (name != DEFECTS and value == 0):
                flags.append(f"  Project {project}: invalid {LABELS[name]} ({value:g}).")

    for outcome in (EFFORT, DEFECTS):
        valid = projects.loc[
            projects[SIZE].gt(0) & projects[outcome].ge(0), [SIZE, outcome]
        ]
        if outcome == EFFORT:
            valid = valid.loc[valid[outcome].gt(0)]
        if len(valid) < 6:
            print(f"  Too few usable records to screen {LABELS[outcome]} by size.")
            continue
        size = np.log(valid[[SIZE]].to_numpy())
        observed = np.log1p(valid[outcome].to_numpy())
        baseline = cross_val_predict(
            TheilSenRegressor(random_state=0), size, observed, cv=LeaveOneOut()
        )
        residuals = observed - baseline
        center = np.median(residuals)
        spread = 1.4826 * np.median(np.abs(residuals - center))
        unusual = np.flatnonzero(
            (np.abs(residuals - center) > 3.5 * spread)
            & (np.abs(residuals) >= np.log(3))
        )
        if not len(unusual):
            print(f"  No unusual {LABELS[outcome]} totals for the recorded size.")
        for i in sorted(unusual, key=lambda i: abs(residuals[i]), reverse=True):
            project = valid.index[i]
            actual = valid[outcome].iloc[i]
            expected = np.expm1(baseline[i])
            flags.append(
                f"  Project {project}: {valid[SIZE].iloc[i]:g} thousand lines, "
                f"{actual:,.1f} {LABELS[outcome]} reported vs "
                f"{expected:,.1f} typical for that size."
            )
    print("\n".join(flags) if flags else "  No records met the review criteria.")


def compare_effort(projects):
    print("\n2. Projects that used much more or much less effort than peers")
    usable = projects.loc[projects[SIZE].gt(0) & projects[EFFORT].gt(0)]
    if len(usable) <= PEER_COUNT:
        print("  Too few projects have both usable size and effort.")
        return

    # Code size gets half the distance weight. Recorded project ratings share
    # the other half, with one-hot encoding so each disagreement counts once.
    ratings = [
        name for name in usable
        if not name[0].isupper() and not name.endswith(("X", "+", "-"))
    ]
    size = np.log2(usable[SIZE].to_numpy())
    size_span = np.ptp(size)
    size_feature = (size / (size_span if size_span else 1)).reshape(-1, 1)
    features = size_feature
    if ratings:
        categories = OneHotEncoder().fit_transform(usable[ratings].fillna("?"))
        features = np.column_stack((size_feature, categories.toarray() / (2 * len(ratings))))
    model = NearestNeighbors(n_neighbors=PEER_COUNT, metric="manhattan").fit(features)
    neighbors = model.kneighbors(return_distance=False)
    effort = usable[EFFORT].to_numpy()
    peer_effort = np.median(effort[neighbors], axis=1)
    ratios = effort / peer_effort

    print("  Baseline: median staff-months of the five closest other projects by")
    print("  code size and recorded project ratings. Effort and defects play no role")
    print("  in choosing peers. The report includes projects flagged for record review.")
    print(f"  Compared {len(usable)} of {len(projects)} projects with usable size and effort.")
    groups = (
        ("At least twice the peer effort", np.flatnonzero(ratios >= 2)),
        ("At most half the peer effort", np.flatnonzero(ratios <= 0.5)),
    )
    for label, indices in groups:
        print(f"\n  {label} ({len(indices)})")
        if not len(indices):
            print("    None.")
        for i in sorted(indices, key=lambda i: abs(np.log(ratios[i])), reverse=True):
            peers = ", ".join(usable.index[neighbors[i]])
            print(
                f"    Project {usable.index[i]:>2}: {effort[i]:>8,.1f} vs "
                f"{peer_effort[i]:>8,.1f} staff-months "
                f"({ratios[i]:.2f} times peer effort; peers {peers})"
            )


def main():
    projects, duplicate_labels = load_projects()
    print(f"NASA93 effort review | {len(projects)} projects\n")
    screen_records(projects, duplicate_labels)
    compare_effort(projects)


if __name__ == "__main__":
    main()
