"""Report historical NASA software trade-offs and budgeting groups."""

from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
FACTORS = {
    "cplx": "Product complexity",
    "rely": "Required reliability",
    "pmat": "Process maturity",
    "data": "Database size rating",
}
RATINGS = {"vl": "very low", "l": "low", "n": "nominal",
           "h": "high", "vh": "very high", "xh": "extra high"}


def dominates(a, b):
    """Compare size, effort and defects in that order."""
    return a != b and a[0] >= b[0] and a[1] <= b[1] and a[2] <= b[2]


def project_types(table, node, rules=()):
    if not node.kids:
        yield " / ".join(rules), node.rows
        return
    factor = table.names[node.at]
    rating = RATINGS.get(node.v, str(node.v))
    label = FACTORS.get(factor, factor)
    for child, rule in zip(node.kids, (f"{label} is {rating}",
                                      f"{label} is rated other than {rating}")):
        yield from project_types(table, child, (*rules, rule))


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    goals = [table.names.index(name) for name in ("Kloc+", "Effort-", "Defects-")]
    id_at = table.names.index("idX")

    def outcomes(row):
        return tuple(row[at] for at in goals)

    complete = [row for row in table.rows if "?" not in outcomes(row)]
    print("Which projects delivered the most software for the least effort and fewest bugs?")
    print(f"Recorded size, effort and defects are available for {len(complete)} "
          f"of {len(table.rows)} projects.")
    if not complete:
        return
    history = ezr.clone(table, complete)
    ranked = sorted(complete, key=lambda row: ezr.ydist(history, row))
    frontier = [row for row in ranked
                if not any(dominates(outcomes(other), outcomes(row)) for other in complete)]

    def print_projects(rows):
        print(f"{'Project ID':>10}  {'1000s of lines':>14}  {'Staff-months':>12}  {'Defects':>9}")
        for row in rows:
            size, effort, defects = outcomes(row)
            print(f"{row[id_at]:>10}  {size:>14,.2f}  {effort:>12,.2f}  {defects:>9,}")

    print("\nBest overall balances after scaling and weighting the three goals equally")
    print_projects(ranked[:5])
    print(f"\n{len(frontier)} projects could only be beaten on one measure by giving up another.")
    print("Examples include the best overall balance, the largest delivery,")
    print("and the projects with the lowest effort and fewest defects.")
    examples = [frontier[0], max(frontier, key=lambda row: outcomes(row)[0]),
                min(frontier, key=lambda row: (outcomes(row)[1], outcomes(row)[2])),
                min(frontier, key=lambda row: outcomes(row)[2])]
    print_projects({row[id_at]: row for row in examples}.values())

    print("\nWhat project types should we budget for differently?")
    print("These groups use project ratings to split the history by observed outcomes.")
    print("Use median effort as a starting point and the historical 75th percentile")
    print("as a higher-effort scenario. Compare the typical size and defect count too.")
    ezr.the.Leaf = 15
    for name, rows in project_types(history, ezr.tree(history, history.rows)):
        sizes, efforts, defects = zip(*(outcomes(row) for row in rows))
        print(f"\n{name} ({len(rows)} projects)")
        print(f"  Median effort {median(efforts):,.1f} staff-months, "
              f"75th percentile {quantiles(efforts, method='inclusive')[2]:,.1f} staff-months")
        print(f"  Median size {median(sizes):,.1f} thousand lines, "
              f"median defects {median(defects):,.0f}")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
