"""Check two claims about project effort and defects in the NASA93dem data."""

import csv
from bisect import bisect_left
from itertools import groupby
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median, quantiles


DATA = Path(__file__).resolve().with_name("data") / "nasa93dem.csv"
SHUFFLES = 19_999
ALPHA = 0.05 / 2  # Allow for the two questions.


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            project = {}
            for header, raw in row.items():
                name = header.strip()
                value = (raw or "").strip()
                if name.endswith("X") or value in {"", "?"}:
                    continue
                if name[0].isupper():
                    value = float(value)
                    if not isfinite(value):
                        continue
                project[name] = value
            yield project


def rank_test(records, cutoffs):
    """Compare outcomes within size bands, shuffling labels within each band."""
    bands = [[] for _ in range(len(cutoffs) + 1)]
    for size, outcome, focal in records:
        bands[bisect_left(cutoffs, size)].append((outcome, focal))

    observed = 0
    pairs = 0
    samples = []
    for band in bands:
        count = sum(focal for _, focal in band)
        if count == 0 or count == len(band):
            continue

        # Use doubled, centered midranks to give tied outcomes half credit
        # and keep the permutation comparisons exact in integer arithmetic.
        ranks = []
        for _, tied in groupby(sorted(band), key=lambda row: row[0]):
            labels = [focal for _, focal in tied]
            rank = 2 * len(ranks) + len(labels) - len(band)
            ranks.extend([rank] * len(labels))
            observed += rank * sum(labels)
        pairs += count * (len(band) - count)
        samples.append((ranks, count))

    if not pairs:
        return None

    rng = Random(93)
    extreme = 0
    for _ in range(SHUFFLES):
        shuffled = sum(sum(rng.sample(ranks, count)) for ranks, count in samples)
        extreme += abs(shuffled) >= abs(observed)
    return (1 + observed / pairs) / 2, (extreme + 1) / (SHUFFLES + 1)


def compare(projects, driver, outcome, ratings, labels, unit, cutoffs):
    records = [
        (row["Kloc+"], row[outcome], row[driver] in ratings[0])
        for row in projects
        if {"Kloc+", outcome, driver} <= row.keys()
        and row[driver] in ratings[0] | ratings[1]
    ]
    for label, focal in zip(labels, (True, False)):
        group = [(size, value) for size, value, flag in records if flag == focal]
        if group:
            sizes, values = zip(*group)
            print(f"  {label} (n={len(group)}) had a median of {median(values):,.1f} "
                  f"{unit} and {median(sizes):,.1f} thousand lines of code.")

    result = rank_test(records, cutoffs)
    if result is None:
        print("  Too few projects in overlapping size bands to compare.")
        return None

    share, p_value = result
    print(f"  Within the same size band, the first group had a higher outcome in "
          f"{share:.0%} of cross-group pairs, counting ties as half "
          f"(shuffle-test p = {p_value:.3f}).")
    if p_value >= ALPHA:
        return "unclear"
    return "higher" if share > 0.5 else "lower"


def main():
    projects = list(read_projects())
    sizes = [row["Kloc+"] for row in projects if "Kloc+" in row]
    cutoffs = quantiles(sizes, n=3, method="inclusive") if len(sizes) >= 2 else []
    print(f"NASA93dem software projects (n={len(projects)})")

    print("\nDo projects with top-rated analysts use less effort?")
    effort = compare(projects, "acap", "Effort-", ({"vh"}, {"h", "n"}),
                     ("Very-high-rated analysts", "High- or nominal-rated analysts"),
                     "staff-months", cutoffs)
    if effort == "lower":
        print("  The top-rated group showed lower effort within size bands.")
    elif effort == "higher":
        print("  The top-rated group showed higher effort within size bands.")
    elif effort == "unclear":
        print("  The records give no clear evidence of lower effort for top-rated analysts.")

    print("\nDo compressed schedules come with more defects?")
    defects = compare(projects, "sced", "Defects-", ({"vl", "l"}, {"n"}),
                      ("Compressed schedules", "Nominal schedules"), "defects", cutoffs)
    if defects == "higher":
        print("  Compressed schedules showed higher defect counts within size bands.")
    elif defects == "lower":
        print("  Compressed schedules showed lower defect counts within size bands.")
    elif defects == "unclear":
        print("  The records give no clear evidence of more defects under compressed schedules.")

    if cutoffs:
        print(f"\nSize bands split at {cutoffs[0]:.1f} and {cutoffs[1]:.1f} thousand "
              "lines of code.")
    print("Each comparison uses projects with the required values. The two-sided tests "
          "shuffle the group labels within size bands and use a 2.5% cutoff per question "
          "to allow for two tests.")
    print("These comparisons account roughly for code size. Other project differences "
          "may explain the results, so the effects of changing staffing or schedules "
          "remain uncertain.")


if __name__ == "__main__":
    main()
