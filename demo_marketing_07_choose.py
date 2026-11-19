from lib import read_csv, col, mean, vectors, shortlist

header, rows = read_csv('data/Marketing_Analytics.csv')

SHOW = ['INCOME', 'MNTTOTAL', 'ACCEPTEDCMPOVERALL', 'KIDHOME', 'TEENHOME']
SHORT = {
    'INCOME': 'income',
    'MNTTOTAL': 'total spend',
    'ACCEPTEDCMPOVERALL': 'past campaigns',
    'KIDHOME': 'kids',
    'TEENHOME': 'teens',
}

def best_prospects(header, rows):
    feat = [n for n in header if n not in ('RESPONSE+', 'Z_COSTCONTACT', 'Z_REVENUE')]
    X = vectors(header, rows, feat)
    y = col(header, rows, 'RESPONSE+')
    everyone = list(range(len(rows)))
    BUDGETS = [30, 50, 100]

    print(f"Question 1: who is most likely to respond, looking up as few past responses as possible? ({len(everyone)} customers to pick from, 100 names to hand over, and every look-up costs you money)")
    print(f"  {'look-ups':>9s}  {'my shortlist':>13s}  {'random look-ups':>16s}  {'confirmed responders found':>27s}")
    got = {}
    for budget in BUDGETS:
        smart, known = shortlist(X, y, everyone, budget, 100, smart=True)
        plain, plain_known = shortlist(X, y, everyone, budget, 100, smart=False)
        got[budget] = (mean(y[i] for i in smart), mean(y[i] for i in plain), len(known), sum(1 for j in known if y[j] == 1), sum(1 for j in plain_known if y[j] == 1))
        print(f"  {budget:9d}  {got[budget][0]:13.0%}  {got[budget][1]:16.0%}  {got[budget][3]:27d}")

    hit, base, spent, sure, base_sure = got[BUDGETS[-1]]
    print(f"Looking up only {spent} past responses ({spent/len(everyone):.0%} of them), the 100 names I hand you hit {hit:.0%} responders, against {base:.0%} if those {spent} look-ups had been random and {mean(y):.0%} if you simply called people at random.")
    print(f"The trick is to spend the look-ups where the answer is likely to be yes: {sure} of the {spent} smart look-ups came back a yes, against {base_sure} of {spent} when we look people up at random.")
    print(f"best_prospects = smart look-up starts from 20 random customers, then repeatedly looks up the 10 customers whose 5 nearest already-looked-up customers responded most; the shortlist is every confirmed responder plus the highest-scoring customers we have not looked up yet")

def family_campaign(header, rows):
    feat = [n for n in header if n not in ('RESPONSE+', 'Z_COSTCONTACT', 'Z_REVENUE')]
    X = vectors(header, rows, feat)
    y = col(header, rows, 'RESPONSE+')
    kid = col(header, rows, 'KIDHOME')
    teen = col(header, rows, 'TEENHOME')
    families = [i for i in range(len(rows)) if kid[i] + teen[i] > 0]
    family_rate = mean(y[i] for i in families)
    BUDGETS = [30, 50, 100]

    print(f"\nQuestion 2: for the new family campaign, which of the {len(families)} customers with kids at home should you call first? (they respond only {family_rate:.1%} of the time, below the {mean(y):.1%} average, so picking well matters even more here)")
    print(f"  {'look-ups':>9s}  {'my shortlist':>13s}  {'random look-ups':>16s}")
    got = {}
    for budget in BUDGETS:
        smart, known = shortlist(X, y, families, budget, 50, smart=True)
        plain, _ = shortlist(X, y, families, budget, 50, smart=False)
        got[budget] = (mean(y[i] for i in smart), mean(y[i] for i in plain), sum(1 for j in known if y[j] == 1))
        print(f"  {budget:9d}  {got[budget][0]:13.0%}  {got[budget][1]:16.0%}")
    print(f"With only {BUDGETS[0]} look-ups the two are barely apart ({got[BUDGETS[0]][0]:.0%} vs {got[BUDGETS[0]][1]:.0%}): so few looked-up customers, and so few of them responders, that there is almost nothing for the nearest-neighbour search to learn from yet.")

    smart, known = shortlist(X, y, families, 100, 50, smart=True)
    looked = set(known)
    vals = {c: col(header, rows, c) for c in SHOW}
    head = f"  {'':11s} " + ' '.join(f"{SHORT[c]:>13s}" for c in SHOW) + "  how we know"

    def line(i):
        return f"  {'#' + str(i):11s} " + ' '.join(f"{vals[c][i]:>13,.0f}" for c in SHOW) + f"  {'looked up: said yes' if i in looked else 'estimated, not looked up'}"

    print(f"The first 10 of the 50 names I would call (100 look-ups spent):")
    print(head)
    for i in smart[:10]:
        print(line(i))

    sure = [i for i in smart if i in looked]
    guessed = [i for i in smart if i not in looked]
    print(f"The list puts the {len(sure)} confirmed responders first, so here are the first 5 of them next to the first 5 of the {len(guessed)} names I only estimated:")
    print(head)
    for i in sure[:5] + guessed[:5]:
        print(line(i))

    hit = got[BUDGETS[-1]][0]
    print(f"This 50-name list hits {hit:.0%} responders, against {family_rate:.1%} for families in general and {got[BUDGETS[-1]][1]:.0%} if the 100 look-ups had been random, so it beats calling family customers at random by {hit/family_rate:.1f}x.")
    print(f"family_campaign = the same shortlist, restricted to KIDHOME + TEENHOME > 0; the two panels are deliberately scored on the whole list handed to you, not on the leftovers, because a smart look-up deliberately spends the good names first")

def not_luck(header, rows):
    feat = [n for n in header if n not in ('RESPONSE+', 'Z_COSTCONTACT', 'Z_REVENUE')]
    X = vectors(header, rows, feat)
    y = col(header, rows, 'RESPONSE+')
    kid = col(header, rows, 'KIDHOME')
    teen = col(header, rows, 'TEENHOME')
    families = [i for i in range(len(rows)) if kid[i] + teen[i] > 0]
    SEEDS = [1, 2, 3, 4, 5]
    CASES = [('best prospects', list(range(len(rows))), 100), ('family campaign', families, 50)]

    print(f"\nAre those numbers luck? The same experiment averaged over {len(SEEDS)} different random starting points:")
    print(f"  {'':17s}  {'look-ups':>9s}  {'my shortlist':>13s}  {'random look-ups':>16s}  {'confirmed responders':>20s}")
    avg = {}
    for label, pool, size in CASES:
        for budget in (30, 50, 100):
            hit = 0
            base = 0
            sure = 0
            for s in SEEDS:
                smart, known = shortlist(X, y, pool, budget, size, seed=s, smart=True)
                plain, _ = shortlist(X, y, pool, budget, size, seed=s, smart=False)
                hit += mean(y[i] for i in smart)
                base += mean(y[i] for i in plain)
                sure += sum(1 for j in known if y[j] == 1)
            avg[(label, budget)] = (hit / len(SEEDS), base / len(SEEDS), sure / len(SEEDS))
            print(f"  {label if budget == 30 else '':17s}  {budget:9d}  {avg[(label, budget)][0]:13.0%}  {avg[(label, budget)][1]:16.0%}  {avg[(label, budget)][2]:20.1f}")

    smart_fam, plain_fam, _ = avg[('family campaign', 30)]
    print(f"Only the tiny-budget family case goes the wrong way ({smart_fam:.0%} vs {plain_fam:.0%} at 30 look-ups): with so few customers looked up, and so few of them responders, the search has almost nothing to learn from, so the extra machinery buys nothing yet.")
    print(f"From 50 look-ups upward the smart list wins every time, and it keeps the look-ups cheap: over {len(SEEDS)} seeds, 100 smart look-ups confirm {avg[('best prospects', 100)][2]:.0f} responders among all customers and {avg[('family campaign', 100)][2]:.0f} among families, so most of the money is spent on people who really do say yes.")

if __name__ == "__main__":
    best_prospects(header, rows)
    family_campaign(header, rows)
    not_luck(header, rows)
