"""Screen NASA93 records and compare recorded effort with similar projects."""

from math import exp, isfinite, log
from statistics import median, quantiles

from demo_nasa93_01_remember import load_projects
from demo_nasa93_02_guess import similar_projects


def screen_records(projects):
    print("Which records should Morgan check against the original logs?")
    usable = []
    flagged = set()
    missing = 0
    for project in projects:
        project_id, size, effort, defects, _ = project
        issues = [
            f"invalid {label} ({value:g})"
            for label, value, minimum in (
                ("size in thousands of lines", size, 0),
                ("effort in staff-months", effort, 0),
                ("defect count", defects, -1),
            )
            if value is not None and (not isfinite(value) or value <= minimum)
        ]
        if issues:
            print(f"  Project {project_id} — " + ", ".join(issues))
            flagged.add(project_id)
        elif size is None or effort is None:
            missing += 1
        else:
            usable.append(project)

    if len(usable) >= 4:
        rates = [log(effort / size) for _, size, effort, _, _ in usable]
        lower_quartile, _, upper_quartile = quantiles(rates, method="inclusive")
        spread = upper_quartile - lower_quartile
        low = lower_quartile - 3 * spread
        high = upper_quartile + 3 * spread
        print(f"The archive-wide screen flags effort rates outside {exp(low):,.2f} to "
              f"{exp(high):,.2f} staff-months per thousand lines. These limits extend "
              "three times the middle-half spread below and above the quartiles "
              "on a logarithmic scale.")
        for (project_id, size, effort, _, _), rate in zip(usable, rates):
            if not low <= rate <= high:
                flagged.add(project_id)
                print(f"  Project {project_id} — {effort:,.1f} staff-months for "
                      f"{size:g} thousand lines ({effort / size:,.1f} staff-months "
                      "per thousand lines). Check the recorded size, effort and units.")
    print(f"{len(flagged)} of {len(projects)} records to check. An extreme rate may be "
          f"genuine. {missing} additional records lack size or effort.")
    return usable, flagged


def compare_effort(projects, flagged):
    print("\nWhich projects used far more or far less effort than similar projects?")
    print("Each comparison uses the three to five closest other projects with the same "
          "complexity rating, between half and twice the project's code size. Records "
          "flagged for review are excluded from the benchmark. Each peer's effort is "
          "scaled in proportion to code size before taking the median.")
    print("Projects are listed if their effort is at least twice or at most half that median.")
    higher, lower = [], []
    compared = 0
    for project_id, size, effort, _, complexity in projects:
        if complexity in {"", "?"}:
            continue
        peers = similar_projects(size, complexity, [
            peer for peer in projects
            if peer[0] != project_id and peer[0] not in flagged
            and size / 2 <= peer[1] <= size * 2
        ])
        if len(peers) < 3:
            continue
        compared += 1
        typical = median(peer[2] * size / peer[1] for peer in peers)
        ratio = effort / typical
        result = ratio, project_id, effort, typical, len(peers)
        if ratio >= 2:
            higher.append(result)
        elif ratio <= 0.5:
            lower.append(result)

    print(f"Compared {compared} projects. {len(projects) - compared} otherwise usable "
          "records lacked enough comparable projects or a complexity rating.")
    for label, results in (("Far more effort", sorted(higher, reverse=True)),
                           ("Far less effort", sorted(lower))):
        print(f"\n{label} ({len(results)} projects)")
        for ratio, project_id, effort, typical, count in results:
            review = " [verify record]" if project_id in flagged else ""
            print(f"  Project {project_id}{review} — {effort:,.1f} staff-months "
                  f"vs. {typical:,.1f} typical ({ratio:.2f}×, {count} peers).")


if __name__ == "__main__":
    compare_effort(*screen_records(list(load_projects())))
