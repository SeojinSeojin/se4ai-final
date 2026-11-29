"""Estimate development effort and QA defect workload for a proposed project."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from demo_nasa93_01_remember import GOALS, load_customers


def proposal_model(projects):
    size = GOALS[0]
    ratings = [
        name for name in projects
        if name[0].islower() and not name.endswith(("+", "-", "X"))
    ]
    inputs = projects[[size, *ratings]].copy()
    inputs[ratings] = inputs[ratings].apply(lambda column: column.str.strip())
    inputs[ratings] = inputs[ratings].replace({"?": float("nan"), "": float("nan")})
    preprocess = ColumnTransformer([
        ("size", SimpleImputer(strategy="median"), [size]),
        ("ratings", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Unknown"),
            OneHotEncoder(handle_unknown="ignore"),
        ), ratings),
    ])
    return inputs, make_pipeline(preprocess, RandomForestRegressor(random_state=42))


def main():
    size, *targets = GOALS
    projects = load_customers("nasa93dem.csv").dropna(subset=targets)
    inputs, model = proposal_model(projects)
    outcomes = projects[targets]
    held_out = cross_val_predict(
        model, inputs, outcomes, cv=KFold(n_splits=5, shuffle=True, random_state=42)
    )
    effort_error, defect_error = mean_absolute_error(outcomes, held_out, multioutput="raw_values")

    # Only the proposal's planned size and ratings are needed to make a prediction.
    proposal = inputs.mode().iloc[[0]].copy()
    proposal[size] = 25.0
    model.fit(inputs, outcomes)
    (effort, defects), = model.predict(proposal)

    print("Example proposal: 25,000 planned lines of code, with the most common")
    print(f"planning ratings from {len(projects)} historical NASA software projects.")
    print()
    print(f"Development budget: about {effort:,.0f} staff-months.")
    print(f"QA workload: plan for about {defects:,.0f} recorded defects.")
    print("Use your team's expected defects handled per tester over the test period")
    print("to translate that workload into a tester count.")
    print()
    print("In checks on projects held out from training, estimates missed by")
    print(f"{effort_error:,.0f} staff-months and {defect_error:,.0f} defects on average.")


if __name__ == "__main__":
    main()
