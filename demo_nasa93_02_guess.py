"""Estimate effort and defects from NASA93 projects of similar size and complexity."""

import argparse
from math import isfinite, log
from statistics import median

from demo_nasa93_01_remember import load_projects


def similar_projects(size, complexity, projects):
    return sorted(
        (row for row in projects
         if row[1] is not None and row[1] > 0 and None not in row[2:4]
         and row[4] == complexity),
        key=lambda row: abs(log(row[1]) - log(size)),
    )[:5]


def main():
    projects = list(load_projects())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kloc", type=float, nargs="?", help="planned size in thousands of lines")
    parser.add_argument("complexity", nargs="?", choices=("l", "n", "h", "vh", "xh"),
                        help="complexity from low (l) to extra high (xh)")
    args = parser.parse_args()

    size, complexity = args.kloc, args.complexity
    if size is None and complexity is None:
        (_, size, _, _, complexity), *projects = projects
        print("No proposal details supplied. This example uses the first NASA93 project's")
        print("size and complexity and leaves that project out of the estimates.")
    elif size is None or not isfinite(size) or size <= 0 or complexity is None:
        parser.error("supply both a positive, finite planned size and a complexity rating")

    peers = similar_projects(size, complexity, projects)
    if not peers:
        parser.error("no historical projects with both outcomes match that complexity")

    _, _, effort, defects, _ = zip(*peers)
    label = dict(l="low", n="nominal", h="high", vh="very high", xh="extra high")
    print(f"\nProposal assumes {size:g} thousand lines and {label[complexity]} complexity.")
    print(f"Budget about {median(effort):,.0f} staff-months.")
    print(f"QA should expect about {median(defects):,.0f} defects.")
    print(f"Both estimates are medians from {len(peers)} projects with the same complexity")
    print("and the closest sizes in proportional terms. Those projects ranged from")
    print(f"{min(effort):,g} to {max(effort):,g} staff-months and "
          f"{min(defects):,} to {max(defects):,} defects.")


if __name__ == "__main__":
    main()
