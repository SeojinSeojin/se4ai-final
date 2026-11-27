"""Flag suspect NASA records and compare project effort with historical peers."""

from math import exp, isfinite, log
from statistics import median, quantiles

from demo_marketing_01_remember import read_moot
from demo_marketing_02_guess import nearest_examples
from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE


PEERS = 5
MIN_PEERS = 3
SHORTLIST = 5


def review_records(projects):
    valid = []
    flagged = []
    for record, row in projects:
        issues = []
        for field, label in ((SIZE, "code size"), (EFFORT, "effort"), (BUGS, "defects")):
            value = row[field]
            if value is not None and (
                not isfinite(value) or value < 0 or (field != BUGS and value == 0)
            ):
                issues.append(f"invalid {label} ({value:g})")
        if issues:
            flagged.append((record, ", ".join(issues)))
        else:
            valid.append((record, row))

    rates = {record: row[EFFORT] / row[SIZE] for record, row in valid
             if row[SIZE] is not None and row[EFFORT] is not None}
    low, high = 0, float("inf")
    print("Which project records should we check against the source?")
    print("Record numbers start at 1 after the CSV header.")
    if len(rates) >= 4:
        q1, _, q3 = quantiles([log(rate) for rate in rates.values()], method="inclusive")
        spread = q3 - q1
        low, high = exp(q1 - 2 * spread), exp(q3 + 2 * spread)
        print(f"Check invalid numbers and effort rates outside {low:.2f} to {high:.2f} "
              "staff-months per 1,000 lines.")
        print("The rate limits extend two interquartile ranges beyond the middle half "
              "of historical rates on a log scale.")
    clean = []
    for record, row in valid:
        rate = rates.get(record)
        if rate is not None and (rate < low or rate > high):
            flagged.append((record, f"{row[EFFORT]:,.1f} staff-months for "
                                    f"{row[SIZE]:g} thousand lines "
                                    f"({rate:.2f} staff-months per 1,000 lines)"))
        else:
            clean.append((record, row))
    for record, reason in sorted(flagged):
        print(f"  Record {record} | {reason}")
    print(f"{len(flagged)} of {len(projects)} flagged. Unusual rates can be genuine.")
    return clean


def compare_effort(projects):
    eligible = [(record, row) for record, row in projects
                if row[SIZE] is not None and row[EFFORT] is not None
                and (row["cplx"] or "").strip() not in ("", "?")]
    comparisons = []
    for record, row in eligible:
        complexity = row["cplx"].strip()
        history = [peer for number, peer in eligible
                   if number != record and peer["cplx"].strip() == complexity]
        peers = nearest_examples(row, history, (SIZE,), EFFORT)[:PEERS]
        if len(peers) >= MIN_PEERS:
            expected = row[SIZE] * median(peer[EFFORT] / peer[SIZE] for peer in peers)
            comparisons.append((row[EFFORT] / expected, record, row, expected, len(peers)))

    print("\nWhich projects used far more or far less effort than similar projects?")
    print(f"Compared {len(comparisons)} of {len(projects)} unflagged projects. Each "
          f"benchmark uses {MIN_PEERS}–{PEERS} other projects with the same complexity "
          "and closest code sizes.")
    print("The median peer effort per 1,000 lines is scaled to the project's size. "
          "Rankings use the ratio of actual to benchmark effort.")
    for label, direction in (("more", 1), ("less", -1)):
        print(f"\nLargest gaps among projects that used {label} effort than peers")
        ranked = sorted(comparisons, key=lambda entry: -direction * entry[0])
        selected = [entry for entry in ranked if direction * (entry[0] - 1) > 0][:SHORTLIST]
        for ratio, record, row, expected, count in selected:
            print(f"  Record {record} | {row[SIZE]:g} thousand lines | "
                  f"{row[EFFORT]:,.1f} actual vs. {expected:,.1f} benchmark staff-months "
                  f"({abs(ratio - 1):.0%} {label}, {count} peers)")
        if not selected:
            print("  No qualifying projects.")


if __name__ == "__main__":
    compare_effort(review_records(list(read_moot(DATA))))
