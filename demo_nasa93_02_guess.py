"""Estimate software effort and defects from NASA project records."""

from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import fit, predict


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    outcomes = {
        "Effort-": ("Budget", "staff-months", ",.1f"),
        "Defects-": ("QA should plan for about", "defects", ",.0f"),
    }

    print(f"No proposal details were supplied. Use the historical medians from "
          f"{len(source.rows)} NASA projects as a starting point.")
    for target, (action, unit, precision) in outcomes.items():
        index = source.names.index(target)
        known = [row[index] for row in source.rows if row[index] != "?"]
        print(f"{action} {median(known):{precision}} {unit}." if known else
              f"No historical {unit} were recorded.")

    example, *training = source.rows
    features = {column.txt for column in source.x} | {"Kloc+"}
    model = fit(source, training, features, outcomes)
    estimates = predict(model, example)
    size = example[source.names.index("Kloc+")]
    print(f"\nExample using the first historical project's ratings and assuming "
          f"{size:g} thousand lines of code.")
    print("These estimates average up to 30 similar projects using size and ratings. "
          "The example project was held out.")
    for target, (action, unit, precision) in outcomes.items():
        estimate = estimates[target]
        print(f"{action} {estimate:{precision}} {unit}." if estimate is not None else
              f"No comparison projects had recorded {unit}.")


if __name__ == "__main__":
    main()
