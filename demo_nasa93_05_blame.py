"""Compare NASA93 projects on size-adjusted effort and defect density."""

from math import exp, isfinite, log
from pathlib import Path
from statistics import median

import ezr


DRIVERS = dict(
    prec='prior experience with similar projects', flex='development flexibility',
    resl='architecture and risk resolution', team='team cohesion',
    pmat='process maturity', rely='required software reliability',
    data='database size relative to code size', cplx='product complexity',
    ruse='required reusability', docu='documentation requirements',
    time='execution time constraints', stor='storage constraints',
    pvol='platform volatility', acap='analyst capability',
    pcap='programmer capability', pcon='personnel continuity',
    apex='application experience', plex='platform experience',
    ltex='language and tool experience', tool='software tool support',
    site='multisite development rating', sced='schedule pressure rating',
)
RATINGS = dict(vl='very low', l='low', n='nominal', h='high',
               vh='very high', xh='extra high')


def measure(row, index, minimum, *, positive=False):
    value = row[index]
    if isinstance(value, (int, float)) and isfinite(value) and value >= minimum:
        if value or not positive:
            return value
    return None


def effort_ratios(projects):
    """Estimate typical effort from other projects using a robust log-log fit."""
    points = [(row, log(size), log(effort)) for row, size, effort in projects]
    ratios = []
    for index, (row, size, effort) in enumerate(points):
        peers = points[:index] + points[index + 1:]
        slopes = [(y2 - y1) / (x2 - x1)
                  for i, (_, x1, y1) in enumerate(peers)
                  for _, x2, y2 in peers[i + 1:] if x2 != x1]
        slope = median(slopes) if slopes else 0
        intercept = median(y - slope * x for _, x, y in peers)
        ratios.append((exp(effort - intercept - slope * size), row))
    return sorted(ratios, key=lambda project: project[0])


def show_drivers(table, worse, comparison):
    """Find ratings substantially more common in the worse group."""
    worse_table = ezr.clone(table, [row for _, row in worse])
    comparison_table = ezr.clone(table, [row for _, row in comparison])
    findings = []
    for col in table.x:
        a = worse_table.cols[col.at]
        b = comparison_table.cols[col.at]
        if not isinstance(a, ezr.Sym) or min(a.n, b.n) < 5:
            continue
        contrasts = []
        for rating, count in a.has.items():
            other = b.has.get(rating, 0)
            gap = count / a.n - other / b.n
            if count >= 5 and gap >= 0.15:
                contrasts.append((gap, rating, count, other))
        if contrasts:
            gap, rating, count, other = max(contrasts)
            findings.append((gap, col.txt, rating, count, a.n, other, b.n))

    for _, name, rating, count, total, other, other_total in sorted(
        findings, key=lambda item: (-item[0], item[1])
    )[:4]:
        print(f'  {RATINGS.get(rating, rating).capitalize()} '
              f'{DRIVERS.get(name, name)} appeared in {count}/{total} '
              f'({count / total:.0%}) versus {other}/{other_total} '
              f'({other / other_total:.0%}) of projects with a recorded rating.')
    if not findings:
        print('  No rating met the minimum frequency and 15-point gap for reporting.')


def main():
    table = ezr.Tbl(ezr.csv(str(Path(__file__).with_name('data') / 'nasa93dem.csv')))
    size_at, effort_at, defects_at = map(table.names.index, ('Kloc+', 'Effort-', 'Defects-'))
    effort_projects = []
    densities = []
    for row in table.rows:
        size = measure(row, size_at, 0, positive=True)
        if size is None:
            continue
        effort = measure(row, effort_at, 0, positive=True)
        defects = measure(row, defects_at, 0)
        if effort is not None:
            effort_projects.append((row, size, effort))
        if defects is not None:
            densities.append((defects / size, row))

    ratios = effort_ratios(effort_projects)
    near = [(ratio, row) for ratio, row in ratios if 0.8 <= ratio <= 1.2]
    above = [(ratio, row) for ratio, row in ratios if ratio > 1.2]
    worst = above[-max(1, len(ratios) // 4):]

    print('Which projects used much more effort than expected?')
    print('  The data has no approved budgets. The comparison uses actual staff-months')
    print('  against typical effort for the same code size, estimated from other projects.')
    print(f'  Of {len(ratios)} usable projects, {len(near)} were within 20% of typical.')
    if worst and near:
        typical_ratio = median(ratio for ratio, _ in worst)
        print(f'  The {len(worst)} projects furthest above typical used a median of '
              f'{typical_ratio:.2f} times expected effort.')
        print('  Their most distinctive ratings compared with the within-20% group were:')
        show_drivers(table, worst, near)
    else:
        print('  There are too few projects for this comparison.')

    print('\nWhat is associated with more bugs per thousand lines?')
    densities.sort(key=lambda project: project[0])
    quarter = len(densities) // 4
    if quarter:
        low, high = densities[:quarter], densities[-quarter:]
        low_rate = median(rate for rate, _ in low)
        high_rate = median(rate for rate, _ in high)
        print(f'  Among {len(densities)} usable projects, the highest and lowest quarters')
        print(f'  ({quarter} each) recorded medians of {high_rate:.1f} and {low_rate:.1f}')
        print('  defects per thousand lines. Ratings more common in the high-defect group were:')
        show_drivers(table, high, low)
    else:
        print('  There are too few projects for this comparison.')
    print('\n  These comparisons look at one rating at a time. Ratings may move together,')
    print('  so the differences show associations. The data gives no release-stage defect counts.')


if __name__ == '__main__':
    main()
