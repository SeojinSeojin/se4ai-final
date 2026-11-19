"""Screen NASA project records and compare effort with similar projects."""

from math import exp, log
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import nearest
from demo_marketing_09_spot import number


PEERS = 8


def main():
    source = ezr.csv("data/nasa93dem.csv")
    header = next(source)
    records = list(source)
    size, effort, defects = (header.index(name) for name in ("Kloc+", "Effort-", "Defects-"))
    project = header.index("idX")
    valid = []
    flagged = {}

    for row in records:
        issues = []
        for col, label in ((size, "size"), (effort, "effort"), (defects, "defects")):
            value = row[col]
            if value != "?" and (not number(value) or value < 0 or (col != defects and value == 0)):
                issues.append(f"invalid {label} ({value})")
        if issues:
            flagged[row[project]] = ", ".join(issues)
        elif row[size] != "?" and row[effort] != "?":
            valid.append(row)

    print("1. Project records to verify")
    if len(valid) >= 4:
        rates = [log(row[effort] / row[size]) for row in valid]
        q1, _, q3 = quantiles(rates, method="inclusive")
        margin = 1.5 * (q3 - q1)
        low, high = exp(q1 - margin), exp(q3 + margin)
        print(f"Check nonpositive size or effort, invalid defect counts, and unusually low or high "
              f"effort for the reported size. The archive's screening range is "
              f"{low:.2f} to {high:.2f} staff-months per thousand lines of code.")
        for row in valid:
            rate = row[effort] / row[size]
            if not low <= rate <= high:
                flagged[row[project]] = f"{rate:,.2f} staff-months per thousand lines"
    for row in records:
        if row[project] in flagged:
            print(f"  Project {row[project]} | size {row[size]} thousand lines | "
                  f"effort {row[effort]} staff-months | {flagged[row[project]]}")
    print(f"{len(flagged)} of {len(records)} records flagged. Check the original records "
          "before correcting any values. Unusual effort can be genuine.")

    print("\n2. Projects that used far more or far less effort than similar projects")
    print(f"For each project, compare with up to {PEERS} other projects within a factor of two "
          "in size, ranked by similarity in size and recorded ratings such as complexity and team capability.")
    print("Flag effort at least twice or at most half the peer median. "
          "Rank each list by staff-months above or below that median.")
    print("Records flagged only for unusual effort per size remain eligible pending verification.")

    # Move size into the comparison inputs while keeping effort and defects as outcomes.
    comparison_header = header.copy()
    comparison_header[size] = "LogKloc"
    rows = [row[:size] + [log(row[size])] + row[size + 1:] for row in valid]
    table = ezr.Tbl([comparison_header, *rows])
    gaps = []
    compared = 0
    for original, query in zip(valid, rows):
        pool = [peer for other, peer in zip(valid, rows)
                if peer is not query and original[size] / 2 <= other[size] <= original[size] * 2]
        peers = nearest(ezr.o(x=table.x, rows=pool), query)[:PEERS]
        if len(peers) < 3:
            continue
        compared += 1
        actual = original[effort]
        typical = median(peer[effort] for peer in peers)
        if actual >= 2 * typical or actual <= typical / 2:
            gaps.append((actual - typical, original, typical, len(peers)))

    print(f"Compared {compared} of {len(records)} projects with at least three eligible peers.")
    for above, heading in ((True, "Far more effort"), (False, "Far less effort")):
        print(f"\n{heading} (staff-months)")
        ranked = sorted((item for item in gaps if (item[0] > 0) == above),
                        key=lambda item: abs(item[0]), reverse=True)
        if not ranked:
            print("  No projects met the threshold.")
        for gap, row, typical, count in ranked:
            note = " | also flagged for verification" if row[project] in flagged else ""
            print(f"  Project {row[project]} ({row[size]:g} thousand lines) | "
                  f"used {row[effort]:,.1f} | median of {count} peers {typical:,.1f} | "
                  f"gap {gap:+,.1f} | {row[effort] / typical:.2f}× peer median{note}")


if __name__ == "__main__":
    main()
