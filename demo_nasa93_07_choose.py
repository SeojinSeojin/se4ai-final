"""Compare NASA93 team and process setups with a small outcome review."""

import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SETUP_FIELDS = ("team", "pmat", "resl", "tool")
GOALS = ("Kloc+", "Effort-", "Defects-")
RATINGS = {"vl": "very low", "l": "low", "n": "nominal",
           "h": "high", "vh": "very high", "xh": "extra high"}
REVIEW_PER_SETUP = 3
FLIGHT_SIZE = 50  # Thousands of lines of code
FLIGHT_BUDGET = 1000  # Staff-months


def cell(name, raw):
    value = raw.strip()
    if value in ("", "?"):
        return None
    return float(value) if name[0].isupper() else value


class Archive:
    def __init__(self):
        with DATA.open(newline="", encoding="utf-8") as source:
            self.rows = list(csv.DictReader(source))
        self.reviewed = {}

    def outcomes(self, index):
        if index not in self.reviewed:
            row = self.rows[index]
            self.reviewed[index] = tuple(cell(name, row[name]) for name in GOALS)
        return self.reviewed[index]

    def candidates(self, flight=False):
        groups = defaultdict(list)
        for index, row in enumerate(self.rows):
            setup = tuple(cell(name, row[name]) for name in SETUP_FIELDS)
            if None in setup:
                continue
            if flight:
                size = cell("Kloc+", row["Kloc+"])
                reliability = cell("rely", row["rely"])
                if (reliability not in {"h", "vh", "xh"} or size is None
                        or not FLIGHT_SIZE / 2 <= size <= FLIGHT_SIZE * 2):
                    continue
            groups[setup].append(index)
        return groups

    def sample(self, indexes):
        # Fix the review list before looking at the effort or defect values.
        observations = []
        for index in indexes[:REVIEW_PER_SETUP]:
            size, effort, defects = self.outcomes(index)
            if None not in (size, effort, defects) and size > 0:
                observations.append((size, effort, defects))
        return observations


def describe(setup):
    labels = ("team cohesion", "process maturity", "risk resolution",
              "software tool use")
    return ", ".join(f"{RATINGS.get(level, level)} {label}"
                     for label, level in zip(labels, setup))


def general_answer(archive):
    rng = random.Random(7)
    summaries = {}
    for setup, indexes in sorted(archive.candidates().items()):
        if len(indexes) < REVIEW_PER_SETUP:
            continue
        rng.shuffle(indexes)
        observations = archive.sample(indexes)
        if len(observations) == REVIEW_PER_SETUP:
            summaries[setup] = tuple(map(median, zip(*observations)))

    print("1. Which setup has the best overall results?")
    if not summaries:
        print("  There were too few complete project files to compare setups.")
        return
    # Scale each goal across the sampled setup medians. Minimize the largest
    # gap from the best median, breaking ties by the sum of all three gaps.
    columns = tuple(zip(*summaries.values()))

    def rank(setup):
        gaps = []
        for name, value, values in zip(GOALS, summaries[setup], columns):
            low, high = min(values), max(values)
            gap = high - value if name.endswith("+") else value - low
            gaps.append(gap / (high - low) if high > low else 0)
        return max(gaps), sum(gaps), setup

    best = min(summaries, key=rank)
    size, effort, defects = summaries[best]
    print(f"  Best balance in the sample: {describe(best)}.")
    print(f"  Median project delivered {size:g} thousand lines of code, used "
          f"{effort:,.0f} staff-months, and had {defects:,.0f} defects.")
    print(f"  Reviewed {len(archive.reviewed)} of {len(archive.rows)} project files "
          f"and compared {len(summaries)} setups with three complete files each.")
    print("  Each eligible setup got a random sample. The winner had the smallest")
    print("  worst gap from the leaders on code delivered, effort, and defects,")
    print("  with all three measured on the same scale.")


def flight_answer(archive):
    print("\n2. Which setup keeps defects lowest for a critical flight project?")
    print(f"  Planning assumptions: {FLIGHT_SIZE} thousand lines of code and a "
          f"{FLIGHT_BUDGET:,} staff-month cap.")
    print("  Used projects rated high or above for required reliability as flight")
    print("  analogs. The archive has no flight/ground label.")
    before = len(archive.reviewed)
    affordable = []
    compared = 0
    for setup, indexes in archive.candidates(flight=True).items():
        if len(indexes) < 2:
            continue
        indexes.sort(key=lambda index: abs(math.log(
            cell("Kloc+", archive.rows[index]["Kloc+"]) / FLIGHT_SIZE)))
        observations = archive.sample(indexes)
        if len(observations) < 2:
            continue
        compared += 1
        efforts = [effort * FLIGHT_SIZE / size for size, effort, _ in observations]
        defects = [defects * FLIGHT_SIZE / size for size, _, defects in observations]
        if max(efforts) <= FLIGHT_BUDGET:
            affordable.append((max(defects), median(defects), max(efforts),
                               setup, len(observations)))

    print(f"  Compared {compared} setups, opening {len(archive.reviewed) - before} "
          f"additional files ({len(archive.reviewed)} distinct files across both decisions).")
    print("  Used up to three projects nearest in size per setup, within half to")
    print("  twice the planned size. Scaled effort and defects in proportion to size.")
    print("  Every reviewed comparison had to fit the cap. Among those setups,")
    print("  the lowest worst-case defect estimate wins.")
    if not affordable:
        print("  The sampled history supports no setup within this budget.")
        return
    worst_defects, typical_defects, worst_effort, best, count = min(affordable)
    print(f"  Recommend {describe(best)}.")
    print(f"  Across {count} comparable files, the scaled estimates had a median of")
    print(f"  {typical_defects:,.0f} defects and a high of {worst_defects:,.0f}. "
          f"Peak effort was {worst_effort:,.0f} staff-months.")
    print("  These are historical comparisons. The recorded projects provide")
    print("  limited evidence for predicting flight performance.")


def main():
    archive = Archive()
    general_answer(archive)
    flight_answer(archive)


if __name__ == "__main__":
    main()
