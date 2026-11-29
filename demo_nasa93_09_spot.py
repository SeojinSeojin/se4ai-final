"""Screen NASA93 records and compare effort with similar past projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
PEER_COUNT = 7
EFFORT_FACTOR = 2
AUDIT_FACTOR = 5
AUDIT_SCORE = 3.5


def read_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    projects.columns = projects.columns.str.strip()
    invalid = {}
    for column in projects:
        values = projects[column].str.strip().replace(["?", ""], np.nan)
        if column[0].isupper() and not column.endswith("X"):
            numbers = pd.to_numeric(values, errors="coerce")
            bad = values.notna() & ~np.isfinite(numbers)
            if column in (SIZE, EFFORT):
                bad |= numbers <= 0
            if column == DEFECTS:
                bad |= (numbers < 0) | (numbers % 1 != 0) & numbers.notna()
            invalid[column] = values[bad]
            values = numbers.mask(bad)
        projects[column] = values
    return projects, invalid


def compare_with_peers(projects, outcome, ratings):
    rows = projects.dropna(subset=[SIZE, outcome])
    if len(rows) < 3:
        return pd.DataFrame(columns=["actual", "expected", "factor", "peers"])

    log_size = np.log(rows[SIZE].to_numpy())
    features = (log_size / np.log(2)).reshape(-1, 1)
    if ratings:
        encoded = OneHotEncoder(sparse_output=False).fit_transform(
            rows[ratings].fillna("(missing)")
        )
        # A doubling in size carries as much weight as disagreement on every rating.
        features = np.column_stack([features, encoded / np.sqrt(2 * len(ratings))])
    neighbors = NearestNeighbors(n_neighbors=min(PEER_COUNT, len(rows) - 1))
    peer_positions = neighbors.fit(features).kneighbors(return_distance=False)

    actual = rows[outcome].to_numpy()
    # A zero defect count is valid. Add one for the defect model's log scale.
    offset = int(outcome == DEFECTS)
    log_actual = np.log(actual + offset)
    expected = np.empty(len(rows))
    for position, peers in enumerate(peer_positions):
        training = np.arange(len(rows)) != position
        slope = HuberRegressor().fit(
            log_size[training, None], log_actual[training]
        ).coef_[0]
        expected[position] = np.median(
            log_actual[peers] + slope * (log_size[position] - log_size[peers])
        )

    return pd.DataFrame(
        {
            "actual": actual,
            "expected": np.maximum(0, np.exp(expected) - offset),
            "factor": np.exp(log_actual - expected),
            "peers": [", ".join(rows["idX"].iloc[peers].fillna("?")) for peers in peer_positions],
        },
        index=rows.index,
    )


def extreme_records(comparisons):
    residual = np.log(comparisons["factor"].astype(float))
    center = residual.median()
    mad = (residual - center).abs().median()
    large_gap = residual.abs() >= np.log(AUDIT_FACTOR)
    return comparisons[large_gap & ((residual - center).abs() > AUDIT_SCORE * 1.4826 * mad)]


def main():
    projects, invalid = read_projects()
    ratings = [
        column for column in projects
        if column[0].islower() and not column.endswith(("X", "+", "-"))
        and projects[column].nunique() > 1
    ]
    effort = compare_with_peers(projects, EFFORT, ratings)
    defects = compare_with_peers(projects, DEFECTS, ratings)
    labels = {SIZE: "size in KLOC", EFFORT: "effort in staff-months", DEFECTS: "defect count"}

    print(f"NASA93 software project review ({len(projects)} records)")
    print("Each benchmark uses up to seven other projects matched on code size and project")
    print("ratings. It takes the median after adjusting each peer's result for size.")
    print("KLOC means thousands of lines of code. Project numbers match the CSV IDs.")

    print("\n1. Possible data-entry errors to check against the source records")
    audit_count = 0
    for column, entries in invalid.items():
        for index, value in entries.items():
            audit_count += 1
            print(f"  Project {projects.at[index, 'idX']}: invalid {labels.get(column, column)} ({value!r}).")
    for column, comparisons in ((EFFORT, effort), (DEFECTS, defects)):
        for index, row in extreme_records(comparisons).iterrows():
            audit_count += 1
            print(
                f"  Project {projects.at[index, 'idX']} ({projects.at[index, SIZE]:,.1f} KLOC): "
                f"recorded {row.actual:,.1f} vs. about {row.expected:,.1f} "
                f"from peers for {labels[column]}."
            )
    if not audit_count:
        print("  No records met the source-check thresholds.")
    print("  The statistical screen requires a fivefold gap and an unusually large")
    print("  departure from the dataset's usual peer gaps. For defects it uses count plus one.")
    print("  Check the original figures and units before correcting any records.")

    print("\n2. Projects that used far more or far less effort than similar projects")
    print("   Effort is in staff-months. The cutoff is at least twice or at most half the peer estimate.")
    for title, group in (
        ("Far more effort", effort[effort.factor >= EFFORT_FACTOR].sort_values("factor", ascending=False)),
        ("Far less effort", effort[effort.factor <= 1 / EFFORT_FACTOR].sort_values("factor")),
    ):
        print(f"\n  {title} ({len(group)})")
        for index, row in group.iterrows():
            print(
                f"  Project {projects.at[index, 'idX']:>3}: {row.actual:>8,.1f} recorded, "
                f"{row.expected:>8,.1f} estimated ({row.factor:.2f}x estimate). Peers: {row.peers}."
            )
    omitted = len(projects) - len(effort)
    print(f"\n  Effort comparison covered {len(effort)} projects ({omitted} without a usable comparison).")


if __name__ == "__main__":
    main()
