"""Audit recorded outcomes and compare staff effort across NASA projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder

SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
PEERS = 7
EFFORT_FACTOR = 3


def read_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str, keep_default_na=False)
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        projects[name] = (
            pd.to_numeric(values, errors="coerce")
            if name[0].isupper() and not name.endswith("X")
            else values
        )
    return projects


def audit(projects, labels):
    print("\n1. Records to check against the source")
    print("A flag is a request to verify the entry and its units. Real projects can be unusual.")
    print("The screen looks for invalid values and outcomes unusually far from the trend for their size.")
    size = projects[SIZE].to_numpy(float)
    valid_size = np.isfinite(size) & (size > 0)
    flags = []
    for name, unit in [(SIZE, "KLOC"), (EFFORT, "staff-months"), (DEFECTS, "defects")]:
        values = projects[name].to_numpy(float)
        valid = np.isfinite(values) & (values >= 0 if name == DEFECTS else values > 0)
        for row in np.flatnonzero(~valid & ~np.isnan(values)):
            flags.append(f"{labels[row]}: {values[row]:g} {unit} is invalid.")
        if name == SIZE:
            continue
        rows = np.flatnonzero(valid & valid_size)
        if len(rows) < 5:
            continue
        x = np.log(size[rows]).reshape(-1, 1)
        y = np.log1p(values[rows])
        # Hold out each record so its own value cannot pull its benchmark toward it.
        fitted = np.empty(len(rows))
        for i in range(len(rows)):
            training = np.arange(len(rows)) != i
            fitted[i] = HuberRegressor().fit(x[training], y[training]).predict(x[i:i + 1])[0]
        residual = y - fitted
        center = np.median(residual)
        spread = 1.4826 * np.median(np.abs(residual - center))
        cutoff = max(np.log(4), 3.5 * spread)
        for i in np.flatnonzero(np.abs(residual - center) >= cutoff):
            row = rows[i]
            usual = max(0, np.expm1(fitted[i] + center))
            flags.append(
                f"{labels[row]}: {values[row]:,.1f} {unit} at {size[row]:g} KLOC. "
                f"The size-based benchmark is {usual:,.1f} {unit}."
            )
    for flag in flags:
        print(f"  {flag}")
    if not flags:
        print("  No records crossed the screening threshold.")


def compare_effort(projects, labels):
    print("\n2. Effort compared with similar projects")
    print("Peers are matched on code size and recorded project ratings. Each project is compared")
    print("with the median effort of up to seven other projects.")
    size = projects[SIZE].to_numpy(float)
    effort = projects[EFFORT].to_numpy(float)
    rows = np.flatnonzero(np.isfinite(size) & (size > 0) & np.isfinite(effort) & (effort > 0))
    print(f"Compared {len(rows)} of {len(projects)} projects with usable size and effort.")
    if len(rows) < 2:
        return

    ratings = [
        name for name in projects
        if name[0].islower() and not name.endswith(("+", "-", "X"))
    ]
    categories = projects.iloc[rows][ratings].fillna("Missing")
    encoded = OneHotEncoder(sparse_output=False).fit_transform(categories)
    # Doubling in size contributes one unit of distance. All ratings together
    # contribute at most one unit, so a distant size match cannot win on ratings alone.
    features = np.column_stack((np.log2(size[rows]), encoded / (2 * len(ratings))))
    model = NearestNeighbors(n_neighbors=min(PEERS, len(rows) - 1), metric="manhattan")
    model.fit(features)
    neighbors = rows[model.kneighbors(return_distance=False)]
    baseline = np.median(effort[neighbors], axis=1)
    ratio = effort[rows] / baseline

    for title, selected in [
        ("Used at least 3 times the peer effort", np.flatnonzero(ratio >= EFFORT_FACTOR)),
        ("Used at most one-third of the peer effort", np.flatnonzero(ratio <= 1 / EFFORT_FACTOR)),
    ]:
        print(f"\n  {title}")
        if not len(selected):
            print("    None.")
        for i in sorted(selected, key=lambda j: -abs(np.log(ratio[j]))):
            row = rows[i]
            peer_ids = ", ".join(str(projects.iloc[p]["idX"]) for p in neighbors[i])
            print(
                f"    {labels[row]} ({size[row]:g} KLOC): {effort[row]:,.1f} staff-months "
                f"vs. {baseline[i]:,.1f} for peers ({ratio[i]:.2f} times the median). "
                f"Peer IDs: {peer_ids}."
            )


def main():
    projects = read_projects()
    labels = [
        f"Project {project_id}" if pd.notna(project_id) else f"CSV row {i + 2}"
        for i, project_id in enumerate(projects["idX"])
    ]
    print(f"NASA software project review ({len(projects)} projects, KLOC = thousand lines of code)")
    audit(projects, labels)
    compare_effort(projects, labels)


if __name__ == "__main__":
    main()
