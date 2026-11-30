from statistics import median as med

from lib import col, nasa_vectors, neighbors, percentile, read_csv, NASA_COLS_SUBSET

header, rows = read_csv("./data/nasa93dem.csv")

ASK_A = "When you say a project will be expensive, explain why in plain words my director will accept."
ASK_B = "When you recommend rejecting a proposal, show me the most similar past projects and how they turned out."
KLOC, EFFORT, IDX = "Kloc+", "Effort-", "idX"

TEST_PROPOSAL = "81"


def justify(proposal, kloc, effort, ids):
    rate = [e / k for k, e in zip(kloc, effort)]
    proposal_index = ids.index(proposal)
    not_proposal = [x for x in range(len(rows)) if x != proposal_index]

    print(ASK_A, "\n", ASK_B, "\n")
    print(
        f"Proposed project {proposal}: {rate[proposal_index]:.1f} staff-months/KLOC vs typical {med(rate):.1f}\n"
    )
    print("Similar Projects:")
    for i in neighbors(
        nasa_vectors(header, rows),
        proposal_index,
        not_proposal,
        3,
    ):
        print(
            f" Project {ids[i]}: {kloc[i]:.0f} KLOC, {effort[i]:.0f} staff-months ({rate[i]:.1f}/KLOC)"
        )


def main():
    kloc, effort, idx = (
        col(header, rows, KLOC),
        col(header, rows, EFFORT),
        col(header, rows, IDX),
    )
    justify(TEST_PROPOSAL, kloc, effort, idx)


if __name__ == "__main__":
    main()
