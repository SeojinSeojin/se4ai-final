"""Replay proposal decisions and measure how much estimates move as history grows."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SIZE = "Kloc+"
OUTCOMES = ["Effort-", "Defects-"]
WARMUP = 15
PANEL_SIZE = 18
STEP = 5
TOLERANCE = 0.10
REQUIRED_CHECKS = 3


def load_history():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    for name in data:
        values = data[name].str.strip().replace({"?": np.nan, "": np.nan})
        data[name] = pd.to_numeric(values, errors="raise") if name[0].isupper() else values
    return data


class ProposalEstimator:
    def __init__(self, history):
        self.features = [
            name for name in history if not name.endswith(("X", "+", "-")) or name == SIZE
        ]
        numeric = [name for name in self.features if name[0].isupper()]
        symbolic = [name for name in self.features if not name[0].isupper()]
        preprocess = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("symbolic", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="missing"),
                OneHotEncoder(handle_unknown="ignore"),
            ), symbolic),
        ])
        rates = history[OUTCOMES].div(history[SIZE], axis=0)
        self.median, self.high = np.quantile(rates, [0.5, 0.8], axis=0)
        self.model = make_pipeline(preprocess, Ridge(alpha=5))
        self.model.fit(self.inputs(history), np.log1p(rates))

    def inputs(self, proposals):
        inputs = proposals[self.features].copy()
        inputs[SIZE] = np.log(inputs[SIZE])
        return inputs

    def predict_rates(self, proposals):
        return np.maximum(0, np.expm1(self.model.predict(self.inputs(proposals))))

    def decide(self, proposal):
        size = proposal[SIZE].iloc[0]
        if pd.isna(size) or size <= 0:
            return "QUESTION | provide a positive planned code size"
        rates = self.predict_rates(proposal)[0]
        effort, defects = rates * size
        labels = np.array(["effort", "defects"])
        if (rates > self.high).any():
            decision = "REJECT"
            reason = " and ".join(labels[rates > self.high]) + " above the historical 80th percentile"
        elif (rates <= self.median).all():
            decision = "APPROVE"
            reason = "both rates at or below historical medians"
        else:
            decision = "QUESTION"
            reason = " and ".join(labels[rates > self.median]) + " above historical median"
        return f"{decision:8} | {effort:,.1f} staff-months, {defects:,.0f} defects | {reason}"


def report_stability(models, panel):
    print("\nWhen have we seen enough completed projects?")
    print(
        f"On the same {len(panel)} reserved proposals, compare estimates after each "
        f"{STEP} added projects. Count a check as stable when at least 90% of proposals "
        f"have both estimates move by at most {TOLERANCE:.0%} from the prior check "
        f"(percentage change uses a minimum baseline of one staff-month or one defect)."
    )
    print(f"Require {REQUIRED_CHECKS} stable checks in a row. The panel stays out of all training.")
    previous = None
    streak = 0
    for count, model in models.items():
        estimates = model.predict_rates(panel) * panel[SIZE].to_numpy()[:, None]
        if previous is None:
            print(f"  {count:2} completed | starting estimates")
        else:
            movement = (np.abs(estimates - previous) / np.maximum(previous, 1)).max(axis=1)
            fraction = np.mean(movement <= TOLERANCE)
            streak = streak + 1 if fraction >= 0.9 else 0
            print(f"  {count:2} completed | {fraction:6.1%} within tolerance | stability streak {streak}")
        previous = estimates
    if streak >= REQUIRED_CHECKS:
        confirmed_at = count - STEP * (streak - REQUIRED_CHECKS)
        print(f"Enough by this rule at {confirmed_at} completed projects. The run holds through {count}.")
    else:
        print(f"Keep collecting completed projects. At {count}, estimates have yet to meet the stability rule.")
    print("This check measures how much estimates move as projects are added. Accuracy is a separate question.")


def main():
    data = load_history().sort_values("YearX", kind="stable").reset_index(drop=True)
    known = data[SIZE].gt(0) & data[OUTCOMES].notna().all(axis=1)
    panel = data.loc[known].tail(PANEL_SIZE)
    stream = data.drop(index=panel.index)
    history = stream.loc[known.loc[stream.index]].iloc[:WARMUP].copy()
    arrivals = stream.drop(index=history.index)
    model = ProposalEstimator(history)
    checkpoints = {len(history): model}

    print("NASA software proposals | budget and defect review")
    print(
        "Historical replay in year order, with CSV order within each year. "
        "Each usable result is added after its proposal decision for this demo."
    )
    print(
        "Assume Kloc is planned size in thousands of lines of code. "
        "Compare estimated staff-months and defects per thousand lines with completed-project rates."
    )
    print(
        "Approve if both rates are at or below their medians. Reject if either exceeds "
        "its 80th percentile. Question everything in between or with missing scope. "
        "These are demo thresholds based on past projects."
    )
    print(f"Starting with {len(history)} completed projects.\n")
    for number, index in enumerate(arrivals.index, start=1):
        row = arrivals.loc[[index]]
        proposal = row[model.features]
        print(f"Proposal {number:2} | project {row['idX'].iloc[0]:>2} | {len(history):2} completed | {model.decide(proposal)}")
        if known.loc[index]:
            history = pd.concat([history, row])
            model = ProposalEstimator(history)
            if (len(history) - WARMUP) % STEP == 0:
                checkpoints[len(history)] = model

    report_stability(checkpoints, panel)


if __name__ == "__main__":
    main()
