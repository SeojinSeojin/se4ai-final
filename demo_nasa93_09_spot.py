"""Review NASA93 records and compare logged effort with similar projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import TheilSenRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"


def load_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        projects[name] = (
            pd.to_numeric(values, errors="coerce")
            if name[0].isupper() and not name.endswith("X")
            else values
        )
    return projects


def size_baseline(projects, outcome):
    """Predict each outcome from size, with the reviewed project held out."""
    size = np.log(projects[[SIZE]].to_numpy())
    logged = np.log(projects[outcome].to_numpy())
    predictions = np.empty(len(projects))
    slopes = np.empty(len(projects))
    for i in range(len(projects)):
        others = np.arange(len(projects)) != i
        model = TheilSenRegressor(random_state=0).fit(size[others], logged[others])
        predictions[i] = model.predict(size[i : i + 1])[0]
        slopes[i] = model.coef_[0]
    return predictions, slopes


def review_records(projects, effort_rows, effort_baseline):
    print("1. Records to verify against the original project logs")
    labels = {SIZE: "code size", EFFORT: "effort", DEFECTS: "defects"}
    flagged = set()
    for i, row in projects.iterrows():
        for field, label in labels.items():
            value = row[field]
            if pd.isna(value):
                print(f"  Project {row['idX']}: {label} is missing or unreadable.")
            elif not np.isfinite(value) or value < 0 or (value == 0 and field != DEFECTS):
                print(f"  Project {row['idX']}: invalid {label} ({value:g}).")
            else:
                continue
            flagged.add(i)

    print("  The size screen flags only extreme gaps in effort or defects.")
    print("  It estimates typical values from other projects based on code size.")
    defect_rows = projects.loc[
        np.isfinite(projects[SIZE]) & projects[SIZE].gt(0)
        & np.isfinite(projects[DEFECTS]) & projects[DEFECTS].gt(0)
    ]
    checks = [(effort_rows, EFFORT, effort_baseline, "staff-months")]
    if len(defect_rows) >= 3:
        checks.append((defect_rows, DEFECTS, size_baseline(defect_rows, DEFECTS)[0], "defects"))
    for rows, outcome, baseline, units in checks:
        if len(rows) < 3:
            continue
        residual = np.log(rows[outcome].to_numpy()) - baseline
        center = np.median(residual)
        spread = 1.4826 * np.median(np.abs(residual - center))
        for position in np.flatnonzero(np.abs(residual - center) > 4 * spread):
            row = rows.iloc[position]
            expected = np.exp(baseline[position])
            ratio = row[outcome] / expected
            flagged.add(row.name)
            print(
                f"  Project {row['idX']}: {row[SIZE]:g} thousand lines, "
                f"{row[outcome]:,.1f} {units} logged vs. {expected:,.1f} typical "
                f"for its size ({ratio:.2f}x)."
            )
    if not flagged:
        print("  No records met the review criteria.")
    print(f"  {len(flagged)} project(s) flagged. Genuine projects can have unusual values.")
    return flagged


def compare_effort(rows, slopes, flagged):
    print("\n2. Projects that used much more or much less effort than peers")
    if len(rows) < 3:
        print("  Too few projects with usable size and effort to compare.")
        return

    ratings = [
        name for name in rows
        if name[0].islower() and not name.endswith(("+", "-", "X"))
    ]
    encoded = OneHotEncoder().fit_transform(rows[ratings].fillna("(missing)")).toarray()
    log_size = np.log(rows[SIZE].to_numpy())
    # One mismatch switches two one-hot entries. Normalize across rating columns.
    features = np.column_stack((log_size, encoded / (2 * len(ratings))))
    count = min(5, len(rows) - 1)
    neighbors = NearestNeighbors(n_neighbors=count, metric="manhattan").fit(features)
    peers = neighbors.kneighbors(return_distance=False)
    effort = rows[EFFORT].to_numpy()
    adjusted = np.log(effort[peers]) + slopes[:, None] * (
        log_size[:, None] - log_size[peers]
    )
    expected = np.median(np.exp(adjusted), axis=1)
    ratios = effort / expected
    print(f"  Compared {len(rows)} projects with their {count} closest peers by code size")
    print("  and project ratings. Typical effort is the peers' median after adjusting")
    print("  for size. Each comparison leaves out the project being evaluated.")
    print("  Review flags are marked with *. Usable flagged records remain eligible.")
    print("  Gaps can reflect real project differences or recording errors.")
    for title, positions in (
        ("Far more effort (at least twice the peer estimate)", np.flatnonzero(ratios >= 2)),
        ("Far less effort (at most half the peer estimate)", np.flatnonzero(ratios <= 0.5)),
    ):
        print(f"\n  {title} — {len(positions)} projects")
        if not len(positions):
            print("    No projects met this threshold.")
        for i in sorted(positions, key=lambda p: -abs(np.log(ratios[p]))):
            row = rows.iloc[i]
            mark = "*" if row.name in flagged else ""
            peer_ids = ", ".join(rows.iloc[peers[i]]["idX"])
            print(
                f"    Project {row['idX']}{mark} ({row[SIZE]:g} thousand lines): "
                f"{effort[i]:,.1f} logged vs. {expected[i]:,.1f} expected staff-months "
                f"({ratios[i]:.2f}x, {effort[i] - expected[i]:+,.1f}). "
                f"Peers: {peer_ids}."
            )


def main():
    projects = load_projects()
    usable = projects.loc[
        np.isfinite(projects[SIZE]) & projects[SIZE].gt(0)
        & np.isfinite(projects[EFFORT]) & projects[EFFORT].gt(0)
    ]
    baseline, slopes = size_baseline(usable, EFFORT) if len(usable) >= 3 else ([], [])
    print(f"NASA software portfolio review ({len(projects)} historical projects)\n")
    flagged = review_records(projects, usable, baseline)
    compare_effort(usable, slopes, flagged)


if __name__ == "__main__":
    main()
