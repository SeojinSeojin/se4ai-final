"""Replay NASA93 proposals and estimate staffing and defect risk for new proposals."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
OUTCOMES = ["Effort-", "Defects-"]
WARMUP_YEAR = 1979
PANEL_SIZE = 10
REVIEW_MARGIN = 0.80
STABILITY_TOLERANCE = 0.10
STABLE_UPDATES = 3


def read_history():
    projects = pd.read_csv(DATA, dtype=str)
    projects = projects.apply(lambda column: column.str.strip()).replace("?", np.nan)
    for name in projects:
        if name[0].isupper():
            projects[name] = pd.to_numeric(projects[name])
    projects = projects.sort_values("YearX", kind="stable")
    fields = [
        name for name in projects
        if not name.endswith(("X", "+", "-")) or name == SIZE
    ]
    return projects, fields


def fit(projects, fields):
    numeric = [name for name in fields if name[0].isupper()]
    symbolic = [name for name in fields if not name[0].isupper()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median"),
            FunctionTransformer(np.log1p),
            StandardScaler(),
        ), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = TransformedTargetRegressor(
        regressor=make_pipeline(preprocess, Ridge(alpha=10, solver="lsqr")),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    labeled = projects.dropna(subset=OUTCOMES)
    return model.fit(labeled[fields], labeled[OUTCOMES])


def predict(model, proposals):
    return np.maximum(model.predict(proposals), 0)


def show_decision(label, estimates, limits, size):
    if pd.isna(size):
        print(f"{label} | QUESTION | Provide the planned code size.")
        return

    ratio = estimates / limits
    if (ratio > 1).any():
        decision = "REJECT"
        reason = "exceeds the limit for " + " and ".join(
            name for name, fraction in zip(("staffing", "defects"), ratio) if fraction > 1
        )
    elif (ratio >= REVIEW_MARGIN).any():
        decision = "QUESTION"
        reason = "an estimate is within 20% of its limit"
    else:
        decision = "APPROVE"
        reason = "both estimates are below 80% of their limits"
    print(f"{label} | {decision} | {estimates[0]:,.1f} staff-months, "
          f"{estimates[1]:,.0f} modeled defects | {reason}")


def biggest_change(current, baseline):
    # Use one unit as the denominator floor near zero.
    return np.max(np.abs(current - baseline) / np.maximum(baseline, 1))


def replay(projects, fields, training, panel, limits):
    model = fit(training, fields)
    previous = anchor = predict(model, panel[fields])
    streak = 0
    settled_at = None
    updates = []

    proposal_number = 0
    for year, arrivals in projects.loc[projects["YearX"] > WARMUP_YEAR].groupby("YearX"):
        estimates = predict(model, arrivals[fields])
        for (_, row), estimate in zip(arrivals.iterrows(), estimates):
            proposal_number += 1
            label = f"Proposal {proposal_number} ({int(year)}, project {row['idX']})"
            show_decision(label, estimate, limits, row[SIZE])

        # Score every proposal in the year before revealing any outcomes from it.
        training = pd.concat([training, arrivals.dropna(subset=OUTCOMES)])
        model = fit(training, fields)
        current = predict(model, panel[fields])
        step_change = biggest_change(current, previous)
        run_change = biggest_change(current, anchor)
        if max(step_change, run_change) <= STABILITY_TOLERANCE:
            streak += 1
            if streak == STABLE_UPDATES:
                settled_at = (len(training), int(year))
        else:
            anchor = current
            streak = 0
            settled_at = None
        previous = current
        updates.append((int(year), len(training), step_change, run_change))

    print("\nWHEN THE ESTIMATES SETTLED")
    print(f"We check both estimates on {len(panel)} fixed projects held out of training.")
    print(f"Both must stay within {STABILITY_TOLERANCE:.0%} for every comparison project "
          f"for {STABLE_UPDATES} annual updates in a row, compared with the previous "
          "update and the start of that run.")
    for year, count, step_change, run_change in updates:
        print(f"  Through {year}, {count} completed projects | largest change "
              f"{step_change:.1%} since last update, {run_change:.1%} from run baseline")
    if settled_at is None:
        print(f"Keep collecting completed projects. The estimates had yet to meet "
              f"the stability rule at the end of the replay with {len(training)} projects.")
    else:
        count, year = settled_at
        print(f"The estimates met the stability rule after {count} completed projects "
              f"in {year} and stayed within tolerance through the end of the replay.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", help="JSON object with planned Kloc+ and optional project ratings")
    parser.add_argument("--budget", type=float, help="Staff-month limit")
    parser.add_argument("--defect-limit", type=float, help="Modeled defect-count limit")
    args = parser.parse_args()

    projects, fields = read_history()
    warmup = projects.loc[projects["YearX"] <= WARMUP_YEAR].dropna(subset=[SIZE, *OUTCOMES])
    panel = warmup.iloc[np.linspace(0, len(warmup) - 1, PANEL_SIZE, dtype=int)]
    training = warmup.drop(index=panel.index)
    limits = training[OUTCOMES].quantile(0.75).to_numpy()
    for i, limit in enumerate([args.budget, args.defect_limit]):
        if limit is not None:
            if not np.isfinite(limit) or limit <= 0:
                parser.error("Limits must be finite positive numbers.")
            limits[i] = limit

    print(f"Decision limits | {limits[0]:,.1f} staff-months and {limits[1]:,.1f} modeled defects.")
    print("Default limits are the upper quartiles of the starting training records.")
    print("Defect estimates reflect modeled counts in NASA93dem.")
    if args.proposal is None:
        print(f"\nPROPOSAL DECISIONS | Starts with {len(training)} completed projects through "
              f"{WARMUP_YEAR}. Each year's outcomes become available after that year's decisions.")
        print("Recorded code size stands in for the planned size available at proposal time.")
        replay(projects, fields, training, panel, limits)
        return

    try:
        proposal = json.loads(args.proposal)
        if not isinstance(proposal, dict) or proposal.keys() - set(fields):
            raise ValueError("Use a JSON object with these fields: " + ", ".join(fields))
        row = pd.DataFrame([proposal], columns=fields)
        for name in fields:
            value = proposal.get(name)
            if isinstance(value, str):
                value = value.strip()
            if value is None or value == "?":
                value = np.nan
            elif name[0].isupper():
                value = float(value)
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{name} must be finite and positive.")
            elif not isinstance(value, str):
                raise ValueError(f"{name} must be a rating string.")
            row[name] = value
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))

    model = fit(projects, fields)
    show_decision("New proposal", predict(model, row)[0], limits, row[SIZE].iloc[0])


if __name__ == "__main__":
    main()
