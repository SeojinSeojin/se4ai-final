"""`same` and `ranks`, ported line for line from ezr.lua (seai26f/src/ezr-lua/ezr.lua).

same(x, y) is True only when Cohen, Cliff's delta and KS all say "no real difference".
"""
from math import sqrt

TINY = 1e-32


def _mu_sd(xs):
    n = len(xs)
    mu = sum(xs) / n
    sd = sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1)) if n > 1 else 0
    return n, mu, sd


def cohen(xs, ys):
    "Mean gap, in pooled-sd units."
    n, mx, sx = _mu_sd(xs)
    m, my, sy = _mu_sd(ys)
    sd = sqrt(((n - 1) * sx ** 2 + (m - 1) * sy ** 2) / (n + m - 2)) if n + m > 2 else 0
    return abs(mx - my) / (sd + TINY)


def ks(xs, ys):
    "Max cdf gap, in critical units. Sorted lists in."
    nx, ny, d, p, q = len(xs), len(ys), 0, 0, 0
    while p < nx and q < ny:
        v = min(xs[p], ys[q])
        while p < nx and xs[p] == v: p += 1
        while q < ny and ys[q] == v: q += 1
        d = max(d, abs(p / nx - q / ny))
    return d / ((nx + ny) / (nx * ny)) ** 0.5


def cliffs(xs, ys):
    "Rank imbalance, 0..1. Sorted lists in."
    gt = lt = j = k = 0
    for x in xs:
        while j < len(ys) and ys[j] < x: j += 1; k = j
        while k < len(ys) and ys[k] == x: k += 1
        gt += j; lt += len(ys) - k
    return abs(gt - lt) / (len(xs) * len(ys))


def same(xs, ys, Cohen=.35, Ks=1.36, Cliffs=.195):
    xs, ys = sorted(xs), sorted(ys)
    return cohen(xs, ys) <= Cohen and cliffs(xs, ys) <= Cliffs and ks(xs, ys) <= Ks


def ranks(d, big=False):
    """d: name -> list of results. Sorted by median (smallest first unless big).
    A treatment `same` as the current best-of-rank shares its rank."""
    dd = {k: sorted(v) for k, v in d.items()}
    mid = lambda t: t[len(t) // 2]
    sign = -1 if big else 1
    out, win, rank, best = {}, [], -1, None
    for k in sorted(dd, key=lambda k: sign * mid(dd[k])):
        if best is None or not same(dd[best], dd[k]):
            rank, best = rank + 1, k
        if rank == 0:
            win.append(k)
        out[k] = rank
    return {"winners": win, "ranks": out}
