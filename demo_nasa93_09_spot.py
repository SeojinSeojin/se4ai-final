"""Screen NASA93 records and compare reported effort with similar projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
PEERS = 7
PEER_FACTOR = 2
AUDIT_Z = 3.5


def read_projects():
    data = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    data = data.apply(lambda column: column.str.strip()).replace({"?": np.nan, "": np.nan})
    for name in data:
        if name[0].isupper() and not name.endswith("X"):
            data[name] = pd.to_numeric(data[name], errors="coerce")
    return data


def project_label(data, row):
    project_id = data.at[row, "idX"]
    project = f"Project {project_id}" if pd.notna(project_id) else "Missing project ID"
    return f"{project} (CSV row {row + 2})"


def size_predictions(log_size, log_effort, eligible):
    """Predict each row from the size-effort trend fitted without its ID."""
    return np.array([
        HuberRegressor().fit(log_size[mask], log_effort[mask]).predict(log_size[i:i + 1])[0]
        for i, mask in enumerate(eligible)
    ])


def peer_predictions(projects, log_size, effort, eligible):
    ratings = [
        name for name in projects
        if name[0].islower() and not name.endswith(("X", "+", "-"))
    ]
    # One-hot mismatch across every rating has the same distance as a size doubling.
    encoded = OneHotEncoder().fit_transform(projects[ratings].fillna("<missing>"))
    rating_distance = pairwise_distances(encoded, metric="euclidean")
    size_distance = (log_size - log_size.T) / np.log(2)
    distances = np.hypot(size_distance, rating_distance / np.sqrt(2 * len(ratings)))
    distances[~eligible] = np.inf
    nearest = np.argsort(distances, axis=1, kind="stable")[:, :PEERS]
    return np.median(effort[nearest], axis=1), nearest


def main():
    data = read_projects()
    print(f"NASA93 effort review | {len(data)} records")
    print("\n1. Records to check against the original paperwork")

    duplicates = data["idX"].notna() & data["idX"].duplicated(keep=False)
    for project_id, rows in data[duplicates].groupby("idX", sort=False):
        locations = ", ".join(str(row + 2) for row in rows.index)
        print(f"  Duplicate project ID {project_id} on CSV rows {locations}.")

    valid = np.isfinite(data[SIZE]) & np.isfinite(data[EFFORT])
    valid &= (data[SIZE] > 0) & (data[EFFORT] > 0)
    for row in data.index[~valid]:
        print(f"  {project_label(data, row)} has missing or invalid size or effort.")

    projects = data.loc[valid]
    rows = projects.index.to_numpy()
    ids = projects["idX"].fillna("").to_numpy()
    eligible = (ids[:, None] != ids[None, :]) | (ids[:, None] == "")
    np.fill_diagonal(eligible, False)
    log_size = np.log(projects[[SIZE]].to_numpy())
    effort = projects[EFFORT].to_numpy()
    log_effort = np.log(effort)

    size_baseline = size_predictions(log_size, log_effort, eligible)
    residual = log_effort - size_baseline
    center = np.median(residual)
    spread = 1.4826 * np.median(np.abs(residual - center))
    flagged = np.abs(residual - center) > AUDIT_Z * spread
    print("  Effort that is unusually far from the overall size trend is a possible")
    print("  recording error. Check the size, effort units and project scope.")
    for i in np.argsort(-np.abs(residual - center)):
        if flagged[i]:
            row = rows[i]
            print(f"  {project_label(data, row)}: {data.at[row, SIZE]:g} thousand lines, "
                  f"{data.at[row, EFFORT]:,.1f} staff-months reported, "
                  f"about {np.exp(size_baseline[i]):,.1f} typical for that size.")
    if not flagged.any():
        print("  No unusually large size-to-effort discrepancies met the audit threshold.")

    baseline, nearest = peer_predictions(projects, log_size, effort, eligible)
    ratio = effort / baseline
    print("\n2. Projects that used much more or less effort than their peers")
    print(f"  Peers are the {PEERS} closest other records by code size and project ratings.")
    print("  The comparison uses their median reported staff-months and excludes")
    print("  records with the same project ID. Possible recording errors remain in the data.")
    for label, factors in (("More", ratio), ("Less", 1 / ratio)):
        print(f"\n  {label} effort (at least a factor of {PEER_FACTOR}):")
        matches = np.argsort(-factors, kind="stable")
        matches = matches[factors[matches] >= PEER_FACTOR]
        if not len(matches):
            print("    None.")
        for i in matches:
            row = rows[i]
            peer_rows = ", ".join(str(rows[j] + 2) for j in nearest[i])
            audit = " [check source]" if flagged[i] or duplicates.at[row] else ""
            print(f"    {project_label(data, row)}: {data.at[row, EFFORT]:,.1f} vs "
                  f"{baseline[i]:,.1f} staff-months "
                  f"({ratio[i]:.2f}× peer median){audit}. "
                  f"Peer CSV rows: {peer_rows}.")


if __name__ == "__main__":
    main()
