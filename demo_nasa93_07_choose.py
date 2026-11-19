"""Choose historical NASA software precedents with a limited outcome review."""

import csv
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
REVIEW_LIMIT = 12
FLIGHT_SIZE = 50
EFFORT_LIMIT = 1800

SETUP = {
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite coordination",
}
LEVELS = dict(vl="very low", l="low", n="nominal", h="high", vh="very high", xh="extra high")


def read_catalog():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source, skipinitialspace=True)
        headers = [name.strip() for name in next(reader)]
        goals = [name for name in headers if name.endswith(("+", "-"))]
        inputs = [name for name in headers if not name.endswith(("+", "-", "X"))]
        catalog, files = {}, {}
        for line, raw in enumerate(reader, start=2):
            cells = dict(zip(headers, (value.strip() for value in raw)))
            catalog[line] = {name: parse(name, cells[name]) for name in inputs + [SIZE]}
            files[line] = cells
    return catalog, files, inputs, goals


def parse(name, value):
    if value == "?":
        return None
    return float(value) if name[0].isupper() else value


def select_reviews(catalog, inputs, flight):
    features = {}
    for name in inputs:
        observed = {row[name] for row in catalog.values() if row[name] is not None}
        if len(observed) > 1:
            features[name] = max(observed) - min(observed) if name[0].isupper() else None

    def distance(left, right):
        gaps = []
        for name, span in features.items():
            a, b = left[name], right[name]
            if a is None or b is None:
                continue
            gaps.append(abs(a - b) / span if span is not None else float(a != b))
        return sum(gaps) / len(gaps) if gaps else 0

    # Cover different project profiles before opening their outcome records.
    selected = list(flight)
    remaining = dict.fromkeys(line for line in catalog if line not in flight)
    while remaining and len(selected) < REVIEW_LIMIT:
        line = max(
            remaining,
            key=lambda candidate: min(
                (distance(catalog[candidate], catalog[prior]) for prior in selected),
                default=0,
            ),
        )
        selected.append(line)
        del remaining[line]
    return selected


def balanced_choice(outcomes, goals):
    complete = {
        line: values for line, values in outcomes.items()
        if all(values[name] is not None for name in goals)
    }
    if not complete:
        return None
    bounds = {
        name: (min(row[name] for row in complete.values()),
               max(row[name] for row in complete.values()))
        for name in goals
    }

    def gap(line):
        values = complete[line]
        losses = []
        for name, (low, high) in bounds.items():
            if high > low:
                loss = high - values[name] if name.endswith("+") else values[name] - low
                losses.append(loss / (high - low))
        return math.hypot(*losses)

    return min(complete, key=gap)


def show(line, catalog, files, outcomes):
    values = outcomes[line]
    print(f"  Historical project {files[line]['idX']} delivered {values[SIZE]:g} thousand "
          f"lines in {values[EFFORT]:g} staff-months with {values[DEFECTS]:,.0f} recorded defects.")
    for name, label in SETUP.items():
        value = catalog[line].get(name)
        print(f"    {label.capitalize()}: {LEVELS.get(value, value or 'unrecorded')}")


def main():
    catalog, files, inputs, goals = read_catalog()
    flight = [
        line for line, profile in catalog.items()
        if profile["rely"] in {"vh", "xh"} and profile[SIZE] is not None
        and FLIGHT_SIZE / 2 <= profile[SIZE] <= FLIGHT_SIZE * 2
    ]
    selected = select_reviews(catalog, inputs, flight)
    outcomes = {
        line: {name: parse(name, files[line][name]) for name in goals}
        for line in selected
    }

    print("1. Best all-around setup with a short file review")
    print(f"  Screened {len(catalog)} catalog entries and reviewed effort and defects "
          f"for {len(selected)} projects, including the flight analogs.")
    print("  Among those reviewed, I gave equal weight to more delivered code, "
          "less effort, and fewer defects after scaling each to its reviewed range.")
    winner = balanced_choice(outcomes, goals)
    if winner is None:
        print("  No reviewed project had all three results recorded.")
    else:
        show(winner, catalog, files, outcomes)

    print("\n2. Fewest defects within budget for a new flight project")
    print(f"  Planning assumptions: {FLIGHT_SIZE} thousand lines and a cap of "
          f"{EFFORT_LIMIT:,} staff-months.")
    print(f"  Reviewed all {len(flight)} projects with very high or extra high required "
          f"reliability and {FLIGHT_SIZE / 2:g}–{FLIGHT_SIZE * 2:g} thousand lines.")
    print("  Required reliability is the proxy for flight work because the catalog has no flight flag.")
    eligible = [
        line for line in flight
        if outcomes[line][EFFORT] is not None and outcomes[line][EFFORT] <= EFFORT_LIMIT
        and outcomes[line][DEFECTS] is not None
    ]
    print(f"  {len(eligible)} cleared the cap with a recorded defect count.")
    if eligible:
        winner = min(eligible, key=lambda line: (outcomes[line][DEFECTS], outcomes[line][EFFORT]))
        show(winner, catalog, files, outcomes)
        print(f"  That precedent came in {EFFORT_LIMIT - outcomes[winner][EFFORT]:g} "
              "staff-months below the assumed cap.")
    else:
        print("  The reviewed flight analogs do not support a choice under this cap.")
    print("  These are historical precedents. Project scope and constraints can change both outcomes.")


if __name__ == "__main__":
    main()
