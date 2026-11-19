"""Compare NASA effort estimates and staffing rules on historical projects."""

from pathlib import Path
from statistics import mean, median

import ezr
from demo_marketing_02_guess import fit, predict
from demo_nasa93_04_flow import TARGETS
from demo_nasa93_08_fix import LEVEL


PEOPLE = ("acap", "pcap", "pcon", "apex", "plex", "ltex")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    effort, defects = TARGETS
    size, effort_col, defect_col = map(source.names.index, ("Kloc+", *TARGETS))
    people = [source.names.index(name) for name in PEOPLE]
    features = {column.txt for column in source.x} | {"Kloc+"}
    rows = [row for row in source.rows
            if "?" not in (row[size], row[effort_col], row[defect_col]) and row[size] > 0]

    size_errors, peer_errors, candidates = [], [], []
    for row in rows:
        history = [other for other in rows if other is not row]
        kloc = row[size]
        rate = median(other[effort_col] / other[size] for other in history)
        estimates = predict(fit(source, history, features, TARGETS), row)
        size_errors.append(abs(rate * kloc - row[effort_col]))
        peer_errors.append(abs(estimates[effort] - row[effort_col]))

        if all(row[i] in LEVEL for i in people):
            # Compare forecast rates against typical rates learned on the same fold.
            defect_rate = median(other[defect_col] / other[size] for other in history)
            advice = (estimates[effort] / rate + estimates[defects] / defect_rate) / kloc
            staffing = sum(LEVEL[row[i]] for i in people)
            candidates.append((row, advice, staffing))

    print("1. Does the effort estimate beat the code-size rule?")
    print(f"Each of {len(rows)} projects was predicted from the other projects. The size rule "
          "uses typical (median) staff-months per thousand lines. The peer estimate "
          "averages effort from up to 30 projects with similar size and ratings.")
    size_error, peer_error = mean(size_errors), mean(peer_errors)
    print(f"Average miss: {size_error:,.1f} staff-months using size alone, "
          f"{peer_error:,.1f} using size and ratings.")
    print("Yes, the peer estimate had a smaller average miss." if peer_error < size_error
          else "No, the peer estimate did not reduce the average miss.")

    print("\n2. Is the advice better than always picking the highest-rated people?")
    budget = len(candidates) // 5
    print(f"Each rule picks {budget} of {len(candidates)} historical projects. The staffing "
          "rule favors higher capability, continuity and experience ratings equally. "
          "The advice favors low forecast effort and defects per thousand lines, "
          "giving each equal weight relative to typical rates.")

    def report(label, key):
        # Stable sorting leaves ties in original file order for both rules.
        selected = sorted(candidates, key=key)[:budget]
        effort_rate = mean(row[effort_col] / row[size] for row, _, _ in selected)
        defect_rate = mean(row[defect_col] / row[size] for row, _, _ in selected)
        print(f"{label}: {effort_rate:,.2f} staff-months and {defect_rate:,.2f} recorded "
              "defects per thousand lines, averaged across the selected projects.")
        return effort_rate, defect_rate

    staffing = report("Highest personnel ratings", lambda item: -item[2])
    advice = report("Peer advice", lambda item: item[1])
    if advice == staffing:
        print("The two rules tied on both measures.")
    elif all(a <= b for a, b in zip(advice, staffing)):
        print("Yes in this historical comparison. The advice improved at least one "
              "measure while matching or improving the other.")
    elif all(a >= b for a, b in zip(advice, staffing)):
        print("No in this historical comparison. The personnel rule matched or beat "
              "the advice on both measures.")
    else:
        print("The result is mixed. The advice picked projects with "
              f"{'lower effort but more defects' if advice[0] < staffing[0] else 'higher effort but fewer defects'} "
              "per thousand lines.")
    top_ratings = [max(LEVEL[row[i]] for row, _, _ in candidates) for i in people]
    all_top = sum(all(LEVEL[row[i]] == top for i, top in zip(people, top_ratings))
                  for row, _, _ in candidates)
    print(f"{all_top} historical projects reached the highest observed rating in "
          "every personnel category.")
    print("This compares projects with their recorded staffing. The effect of assigning "
          "top-rated people to every new project remains unknown.")


if __name__ == "__main__":
    main()
