"""Explain an illustrative NASA93 budget decision using comparable projects."""

from heapq import nsmallest
from math import log

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_customers, typical
from demo_nasa93_04_flow import REJECT_OVER, complete, review


def main():
    size = 200
    caps = (500, 5000)
    projects = [(line, row) for line, row in read_customers(DATA) if complete(row)]
    # Match the proposal review's size comparison and retain the source line labels.
    peers = nsmallest(10, projects, key=lambda entry: abs(log(entry[1][SIZE]) - log(size)))
    peer_rows = [row for _, row in peers]
    history = [row for _, row in projects]

    print(f"Example proposal for {size:,} thousand lines of code")
    print(f"Assumed limits are {caps[0]:,} staff-months and {caps[1]:,} defects.")
    print("\n1. Why do we expect this project to be expensive?")
    print(f"The proposal is for {size:,} thousand lines, versus a median historical")
    print(f"size of {typical(history, SIZE)} thousand lines. Projects closest to this")
    print(f"size took a median of {typical(peer_rows, EFFORT)} staff-months,")
    print(f"versus {typical(history, EFFORT)} across the full history.")
    print("The staffing estimate reflects the amount of software planned and")
    print("what projects of that scale actually took to deliver.")

    print("\n2. Why reject it, and how did the closest projects turn out?")
    print(review(size, caps, peer_rows))
    print("The review rule calls for rejection if either estimate exceeds its limit")
    print(f"by more than {REJECT_OVER - 1:.0%}.")
    effort_over = sum(row[EFFORT] > caps[0] for row in peer_rows)
    defects_over = sum(row[DEFECTS] > caps[1] for row in peer_rows)
    print(f"Of the {len(peers)} closest projects, {effort_over} used more staff time than")
    print(f"this proposal allows and {defects_over} recorded more defects than its limit.")
    print("Matches use only how close delivered code size is to the proposed size")
    print("in relative terms. Use the CSV line to look up each past project.")
    print(f"{'CSV line':>8}  {'1,000 lines':>12}  {'Staff-months':>13}  {'Defects':>9}")
    for line, row in peers:
        print(f"{line:8}  {row[SIZE]:12,.1f}  {row[EFFORT]:13,.1f}  {row[DEFECTS]:9,.0f}")


if __name__ == "__main__":
    main()
