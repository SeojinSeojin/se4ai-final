from collections import Counter

from lib import read_csv, col, mean, purchases, percentile, vectors, dup_groups, surprise

header, rows = read_csv('data/Marketing_Analytics.csv')

def find_rule_breaks(header, rows):
    regular = col(header, rows, 'MNTREGULARPRODS')
    deals = col(header, rows, 'NUMDEALSPURCHASES+')
    total = col(header, rows, 'MNTTOTAL')
    income = col(header, rows, 'INCOME')
    buys = purchases(header, rows)

    return {
        'gold products worth more than the whole bill': [i for i in range(len(rows)) if regular[i] < 0],
        'more discount buys than buys of any kind': [i for i in range(len(rows)) if deals[i] > buys[i]],
        'spent money without ever buying anything': [i for i in range(len(rows)) if buys[i] == 0 and total[i] > 0],
        'yearly income below $5,000': [i for i in range(len(rows)) if income[i] < 5000],
    }

def almost_same(rows, blank):
    return [g for g in dup_groups(rows, blank) if rows[g[0]] != rows[g[1]]]

def typo_suspects(header, rows):
    gold = col(header, rows, 'MNTGOLDPRODS')
    deals = col(header, rows, 'NUMDEALSPURCHASES+')
    total = col(header, rows, 'MNTTOTAL')
    income = col(header, rows, 'INCOME')
    buys = purchases(header, rows)
    rules = find_rule_breaks(header, rows)

    print(f"Question 1: which customer records are probably typos? ({len(rows)} records checked against {len(rules)} rules that every real customer must obey)")
    for name, bad in rules.items():
        print(f"- {name}: {len(bad)} customers -> {', '.join('#' + str(i) for i in bad)}")
    i = rules['gold products worth more than the whole bill'][0]
    print(f"    e.g. #{i} bought gold worth ${gold[i]:,.0f} but the total bill says ${total[i]:,.0f}")
    i = rules['more discount buys than buys of any kind'][0]
    print(f"    e.g. #{i} has {deals[i]:.0f} discount buys but only {buys[i]:.0f} of any kind")
    i = rules['spent money without ever buying anything'][0]
    print(f"    e.g. #{i} counts {buys[i]:.0f} buys of any kind but is credited with ${total[i]:,.0f} spent")
    i = rules['yearly income below $5,000'][0]
    print(f"    e.g. #{i} earns ${income[i]:,.0f} a year and still spent ${total[i]:,.0f}")

    broken = {}
    for name, bad in rules.items():
        for i in bad:
            broken.setdefault(i, []).append(name)
    order = sorted(broken, key=lambda i: -len(broken[i]))
    worst = [i for i in order if len(broken[i]) > 1]
    print(f"{len(broken)} customers break at least one rule; {len(worst)} of them break two or more, and those are the ones to pull first:")
    for i in order:
        n = len(broken[i])
        print(f"- #{i}: breaks {n} rule{'s' if n > 1 else ''} -> {'; '.join(broken[i])}")

    groups = dup_groups(rows)
    extra = sum(len(g) - 1 for g in groups)
    print(f"- {len(groups)} groups of identical rows carry {extra} surplus rows ({extra/len(rows):.1%} of the file), e.g. {'; '.join('#%d = #%d' % (g[0], g[1]) for g in groups[:3])}; these look like the same person entered more than once")
    marital = {k for k in range(len(header)) if header[k].startswith('MARITAL_')}
    near_marital = almost_same(rows, marital)
    near_answer = almost_same(rows, {header.index('RESPONSE+')})
    print(f"- near-copies are the same trap in disguise: {len(near_marital)} pairs match on every column except the marital field (e.g. #{near_marital[0][0]} and #{near_marital[0][1]}), and {len(near_answer)} pairs match on every column except RESPONSE+ (e.g. #{near_answer[0][0]} and #{near_answer[0][1]}), so the same profile is on file once as a responder and once as a non-responder -- no rule can settle which is true")

    same = [i for i in range(len(rows)) if income[i] == 7500]
    top2 = Counter(income).most_common(2)
    print(f"- INCOME = ${top2[0][0]:,.0f} appears on {top2[0][1]} customers ({', '.join('#' + str(i) for i in same)}), making it the most common income in the file while the runner-up value only appears {top2[1][1]} times -- that smells like a placeholder typed in when the real income was unknown")

    money = ['MNTFRUITS', 'MNTSWEETPRODUCTS', 'MNTFISHPRODUCTS', 'MNTGOLDPRODS', 'MNTMEATPRODUCTS']
    fences = []
    for name in money:
        values = col(header, rows, name)
        q1 = percentile(values, 0.25)
        q3 = percentile(values, 0.75)
        fences.append((name, sum(1 for v in values if v > q3 + 3 * (q3 - q1))))
    print(f"Why rules and not a statistical outlier fence? These money columns are heavily skewed, so a 3xIQR fence would mark {', '.join(f'{n} in {c}' for c, n in fences)} as 'wrong' -- they are mostly genuine big spenders, not typos. A rule that must hold for every real customer catches {len(broken)} records instead of hundreds.")

    print(f"In short: pull #{order[0]} first, de-duplicate the {extra} surplus rows before any counting, and ask whoever enters the data what ${top2[0][0]:,.0f} really means.")
    print(f"typo_suspects = four rules that must hold for every customer (gold bill <= total bill, discount buys <= all buys, no spending without a buy, income >= $5,000), plus exact duplicate rows and one suspicious repeated income value")

def unusual_spending(header, rows):
    fam = ['INCOME', 'KIDHOME', 'TEENHOME'] + [n for n in header if n.startswith('MARITAL_')]
    X = vectors(header, rows, fam)
    spend = col(header, rows, 'MNTTOTAL')
    income = col(header, rows, 'INCOME')
    kid = col(header, rows, 'KIDHOME')
    teen = col(header, rows, 'TEENHOME')

    print(f"\nQuestion 2: who spends far more, or far less, than people with a similar income and family? (each of the {len(rows)} customers against their 10 nearest look-alikes on {len(fam)} columns)")
    ranked = []
    for i in range(len(rows)):
        m, z = surprise(X, spend, i, 10)
        ranked.append((z, i, spend[i], m))
    ranked.sort()

    print(f"  {'':9s} {'income':>9s} {'kids':>4s} {'teens':>5s} {'they spend':>10s} {'look-alikes':>11s} {'z':>7s}")
    for z, i, s, m in ranked[:5]:
        print(f"  {'#' + str(i):9s} {income[i]:9,.0f} {kid[i]:4.0f} {teen[i]:5.0f} {s:10,.0f} {m:11,.0f} {z:+7.1f}")
    print("  ...")
    for z, i, s, m in ranked[-5:][::-1]:
        print(f"  {'#' + str(i):9s} {income[i]:9,.0f} {kid[i]:4.0f} {teen[i]:5.0f} {s:10,.0f} {m:11,.0f} {z:+7.1f}")

    flagged = [r for r in ranked if abs(r[0]) > 3]
    high = [r for r in flagged if r[0] > 0]
    print(f"{len(flagged)} of the {len(rows)} customers sit more than 3 spreads away from their look-alikes: {len(high)} spend more than their peer group, {len(flagged) - len(high)} spend less.")

    broken = set()
    for bad in find_rule_breaks(header, rows).values():
        broken |= set(bad)
    both = [r for r in ranked[:5] + ranked[-5:] if r[1] in broken]
    if len(both) > 0:
        z, i, s, m = max(both, key=lambda r: abs(r[0]))
        print(f"Cross-check with question 1: {len(both)} of these 10 are already on the typo list, and the most extreme of them is #{i}: income ${income[i]:,.0f} a year against ${s:,.0f} spent. So part of what looks like 'spends unusually more' is a broken record, and it has to be checked before anyone markets to it.")
    print(f"unusual_spending = similar means the 10 nearest customers on INCOME, KIDHOME, TEENHOME and marital status; surprise = (their spend - the average of those 10) / (their spread + 1), and |surprise| > 3 is flagged")

if __name__ == "__main__":
    typo_suspects(header, rows)
    unusual_spending(header, rows)
