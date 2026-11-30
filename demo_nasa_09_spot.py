from lib import col, nasa_vectors, read_csv, surprise

header, rows = read_csv("./data/nasa93dem.csv")
KLOC, EFFORT, DEFECTS, IDS = "Kloc+", "Effort-", "Defects-", "idX"

ASK_A = "Flag records that are probably typos, like a tiny project logging thousands of staff-months."
ASK_B = "Which projects used far more, or far less, effort than similar projects?"


def compare_to_similar(rate, ids, k=10):
    res = []
    X = nasa_vectors(header, rows)
    scores = []
    for i in range(len(rows)):
        typical, score = surprise(X, rate, i, k)
        scores.append((score, i, typical))
    scores.sort()
    for score, i, typical in scores[:3] + scores[-3:]:
        res.append(
            f" project {ids[i]}: {rate[i]:.1f} Staff-months/KLOC vs about {typical:.1f} for similar projects ({score:+.2f})"
        )
    return res


def main():
    kloc, effort, ids = (
        col(header, rows, KLOC),
        col(header, rows, EFFORT),
        col(header, rows, IDS),
    )
    rate = [e / k for k, e in zip(kloc, effort)]

    outliers = compare_to_similar(rate, ids)

    print(ASK_A)
    print("Possible data entry error:")
    print(outliers[-1])
    print()
    print(ASK_B)
    print("Full list of unusual entries:")
    for i in outliers:
        print(i)


if __name__ == "__main__":
    main()
