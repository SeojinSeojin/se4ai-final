from lib import read_csv, col, mean, norm, vectors, split, neighbors, compare

header, rows = read_csv('data/Marketing_Analytics.csv')

def race(header, rows):
    feat = [n for n in header if n not in ('RESPONSE+', 'Z_COSTCONTACT', 'Z_REVENUE')]
    X = vectors(header, rows, feat)
    y = col(header, rows, 'RESPONSE+')
    income = col(header, rows, 'INCOME')
    habit = [a + b for a, b in zip(norm(col(header, rows, 'MNTTOTAL')), norm(col(header, rows, 'ACCEPTEDCMPOVERALL')))]
    TOP = 50
    ROUNDS = 10

    ours = []
    rich = []
    habit_hits = []
    random_hits = []

    print(f"Two questions in one race: is my advice better than the obvious shortcuts? ({len(rows)} customers, {TOP} calls per round, {ROUNDS} random 80/20 splits, hit rate = share of those {TOP} who responded)")
    print(f"  {'round':5s} {'my advice':>10s} {'richest':>8s} {'habit':>7s} {'random':>7s}")
    for seed in range(1, ROUNDS + 1):
        train, test = split(len(rows), 0.8, seed)
        p = {}
        for t in test:
            p[t] = mean(y[j] for j in neighbors(X, t, train, 5))
        mine = sorted(test, key=lambda t: (p[t], income[t]), reverse=True)[:TOP]
        by_income = sorted(test, key=lambda t: income[t], reverse=True)[:TOP]
        by_habit = sorted(test, key=lambda t: habit[t], reverse=True)[:TOP]
        ours.append(mean(y[i] for i in mine))
        rich.append(mean(y[i] for i in by_income))
        habit_hits.append(mean(y[i] for i in by_habit))
        random_hits.append(mean(y[t] for t in test))
        print(f"  {seed:5d} {ours[-1]:10.0%} {rich[-1]:8.0%} {habit_hits[-1]:7.0%} {random_hits[-1]:7.0%}")
    print(f"  {'mean':5s} {mean(ours):10.1%} {mean(rich):8.1%} {mean(habit_hits):7.1%} {mean(random_hits):7.1%}")

    d, strength, p_value, wins = compare(ours, rich)
    print(f"\nQuestion 1: we could just contact our richest customers -- is my advice any better than that?")
    print(f"- my list brings in {mean(ours):.0%} responders per {TOP} calls, the richest customers bring in {mean(rich):.0%}, and calling {TOP} people at random brings in {mean(random_hits):.0%}.")
    print(f"- my list wins in {wins} of the {ROUNDS} rounds; delta {d:+.2f} ({strength}), p {p_value:.3f} -> {'clearly better, and not luck' if p_value < 0.05 and abs(d) >= 0.147 else 'ahead, but not proven'}")

    d, strength, p_value, wins = compare(ours, habit_hits)
    print(f"\nQuestion 2: you already contact the customers who spent the most and said yes to the most past campaigns -- does my advice find more responders?")
    print(f"- my list brings in {mean(ours):.0%} against {mean(habit_hits):.0%} for your current rule ({100 * (mean(ours) - mean(habit_hits)):+.0f} percentage points on average), and my list wins in {wins} of the {ROUNDS} rounds.")
    if p_value < 0.05 and abs(d) >= 0.147:
        print(f"- delta {d:+.2f} ({strength}), p {p_value:.3f} -> better, and not luck.")
    else:
        print(f"- but delta {d:+.2f} ({strength}) with p {p_value:.3f}: a gap at least this big shows up {p_value:.0%} of the time when the two lists are equally good, so the honest answer is ahead on average, not yet proven.")
        print(f"- that is no accident: 1-5 found that exactly the two columns your current rule uses, past campaigns accepted and total spending, are the strongest separators between people who respond and people who do not, so this opponent is genuinely hard to beat.")

    print(f"race = each of {ROUNDS} random 80/20 splits, every method picks {TOP} from the same test customers, hit rate is the share of those who responded; 'better' needs p < 0.05 over 1000 shuffles AND at least a small Cliff's delta (0.147)")
    print(f"Ten marketing questions, one toolkit: turn customers into vectors, compare with the nearest neighbours, and check every difference with Cliff's delta plus a permutation test.")

if __name__ == "__main__":
    race(header, rows)
