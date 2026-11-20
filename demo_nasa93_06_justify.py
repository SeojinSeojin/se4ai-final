"""Explain an effort forecast and review comparable NASA93 projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
OUTCOMES = ["Effort-", "Defects-"]
LABELS = {
    "prec": "familiarity with this kind of project",
    "flex": "development flexibility",
    "resl": "early resolution of architecture risks",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size relative to program size",
    "cplx": "software complexity",
    "ruse": "required software reuse",
    "docu": "documentation requirements",
    "time": "runtime constraints",
    "stor": "memory constraints",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "staff continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development support",
    "sced": "schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def rating(value):
    return RATINGS.get(value, str(value))


def main():
    projects = pd.read_csv(DATA, dtype=str, skipinitialspace=True)
    for name in projects:
        column = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(column) if name[0].isupper() else column

    inputs = [name for name in projects if not name.endswith(("+", "-", "X"))]
    labeled = projects.dropna(subset=OUTCOMES)
    history, proposals = train_test_split(labeled, test_size=0.25, random_state=42)
    # Constant or entirely missing inputs cannot distinguish historical projects.
    inputs = [name for name in inputs if history[name].nunique() > 1]
    numeric = [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if name[0].islower()]
    history_x, proposal_x = history[inputs], proposals[inputs]
    encoding = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                      MinMaxScaler(clip=True)), numeric),
            ("symbolic", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="missing"),
                OneHotEncoder(handle_unknown="ignore")), symbolic),
        ],
        # A categorical mismatch changes two indicators, each by 0.5.
        transformer_weights={"symbolic": 0.5},
    )
    history_encoded = encoding.fit_transform(history_x)
    proposal_encoded = encoding.transform(proposal_x)
    model = Ridge(alpha=1.0, solver="lsqr").fit(
        history_encoded, np.log1p(history[OUTCOMES])
    )
    forecasts = pd.DataFrame(
        np.expm1(model.predict(proposal_encoded)).clip(min=0),
        index=proposals.index, columns=OUTCOMES,
    )
    limits = history[OUTCOMES].quantile(0.75)
    relative = forecasts.div(limits)
    # Choose the held-out proposal with the strongest combined warning.
    selected = relative.min(axis=1).idxmax()
    proposal = proposal_x.loc[[selected]]
    forecast = forecasts.loc[selected]
    errors = mean_absolute_error(proposals[OUTCOMES], forecasts, multioutput="raw_values")

    print("NASA93 budget review")
    print(f"Fitted on {len(history)} past projects and checked on {len(proposals)} held-out projects.")
    print(f"Average absolute forecast errors were {errors[0]:,.0f} staff-months "
          f"and {errors[1]:,.0f} defects.")
    print("The forecast uses proposal ratings. Delivered code size and recorded outcomes "
          "are kept out of the inputs.")
    print(f"Example proposal {projects.at[selected, 'idX']} was selected from the held-out "
          "projects for its high forecasts on both measures.")

    reference = history_x.mode().iloc[[0]].copy()
    for name in numeric:
        reference[name] = history_x[name].median()
    reference_effort = model.predict(encoding.transform(reference))[0, 0]
    print("\n1. Why the effort forecast is high")
    print(f"The forecast is {forecast['Effort-']:,.0f} staff-months. The same model "
          f"estimates {np.expm1(reference_effort):,.0f} staff-months for a profile "
          "with the usual historical ratings.")
    effects = []
    for name in inputs:
        comparison = reference.copy()
        comparison[name] = proposal.iloc[0][name]
        effect = model.predict(encoding.transform(comparison))[0, 0] - reference_effort
        effects.append((effect, name))
    for effect, name in sorted(effects, reverse=True)[:3]:
        if effect > 0:
            increase = np.exp(reference_effort) * np.expm1(effect)
            print(f"  {LABELS.get(name, name).capitalize()} is "
                  f"{rating(proposal.iloc[0][name])} versus {rating(reference.iloc[0][name])} "
                  f"in the reference profile. This raises the model estimate by "
                  f"about {increase:,.0f} staff-months when that rating alone changes.")
    print("Each comparison starts from the usual profile. The model combines all ratings "
          "in the final forecast. These effects reflect historical associations.")

    print("\n2. Budget decision and the closest past projects")
    print("For this demonstration, either forecast above the historical upper quartile "
          "triggers a recommendation to reject as submitted.")
    print(f"Review limits are {limits['Effort-']:,.0f} staff-months "
          f"and {limits['Defects-']:,.0f} recorded defects.")
    print(f"The forecasts are {forecast['Effort-']:,.0f} staff-months "
          f"and {forecast['Defects-']:,.0f} defects.")
    exceeded = [
        label for name, label in zip(OUTCOMES, ("effort", "defect count"))
        if forecast[name] > limits[name]
    ]
    if exceeded:
        print(f"Reject as submitted. The {' and '.join(exceeded)} forecast exceeds "
              "the review limit.")
    else:
        print("Pass this screen. Both forecasts are within the review limits.")
    neighbors = NearestNeighbors(n_neighbors=5, metric="manhattan", algorithm="brute")
    neighbors.fit(history_encoded)
    distances, positions = neighbors.kneighbors(encoding.transform(proposal))
    print("The five closest cases are ranked by differences in proposal inputs. "
          "A distance of zero means the inputs used for comparison match.")
    print("  Project   Distance   Staff-months    Defects   Code (1,000 lines)")
    matches = history.iloc[positions[0]]
    for distance, (_, case) in zip(distances[0], matches.iterrows()):
        print(f"  {case['idX']:>7}   {distance:>8.2f}   {case['Effort-']:>12,.0f} "
              f"  {case['Defects-']:>8,.0f}   {case['Kloc+']:>14,.1f}")
    over = matches[OUTCOMES].gt(limits)
    print(f"Among these five, {over['Effort-'].sum()} exceeded the effort limit "
          f"and {over['Defects-'].sum()} exceeded the defect limit. Delivered code size "
          "puts the raw defect counts in context.")


if __name__ == "__main__":
    main()
