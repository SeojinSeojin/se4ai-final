"""Tune ezr with ezr (uproj.md, "When ezr loses", option b). Source of the report's ezr-tuning table.

1. 41 settings of ezr.py's low-level controls (Start, Few, Cuts, Leaf): the defaults plus
   40 random picks (rng seed 1). The meta controls Stop (label budget) and Check stay default.
2. Score each setting by ezr's own holdout -> wins (100 = best row, 0 = an average row),
   mean over the same 20 seeds (1..20) per domain.
3. Write that as a MOOT csv (controls as x, Wins per domain as + goals) and let ezr's
   acquire pick a setting with 12 labels; also note the best of all 41 rows.
4. Re-check default vs ezr's pick vs best-of-41 on 100 fresh seeds (201..300) with same().

Usage:  python harness/ezr_tune.py
Writes: results/ezr_tuning.csv        (step 2: one row per setting)
        results/ezr_tuning_check.csv  (step 4: mean/median wins and same() per domain)
"""
import random, statistics as st, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib" / "ezr"))
sys.path.insert(1, str(ROOT / "harness"))
import ezr
from stats import same

DOMAINS = {"marketing": "Marketing_Analytics.csv",
           "telco": "WA_Fn-UseC_-Telco-Customer-Churn.csv",
           "nasa93": "nasa93dem.csv"}
SPACE = {"Start": [2, 4, 8, 16], "Few": [32, 64, 128, 256, 512],
         "Cuts": [2, 4, 8, 16], "Leaf": [2, 3, 4, 6, 8]}
DEFAULT = {k: ezr.the._defaults[k] for k in SPACE}
TBL = {d: ezr.Tbl(ezr.csv(str(ROOT / "data" / f))) for d, f in DOMAINS.items()}
TUNE_SEEDS = list(range(1, 21))
CHECK_SEEDS = list(range(201, 301))


def score(cfg, dom, seeds):
    tbl, out = TBL[dom], []
    w = ezr.wins(tbl)
    for s in seeds:
        ezr.the.update(ezr.the._defaults)
        ezr.the.update(cfg)
        random.seed(s)
        out.append(w(ezr.holdout(tbl)))
    ezr.the.update(ezr.the._defaults)
    return out


def main():
    t0 = time.time()
    r = random.Random(1)
    configs = [DEFAULT] + [{k: r.choice(v) for k, v in SPACE.items()} for _ in range(40)]

    rows = []
    for i, cfg in enumerate(configs):
        w = {d: st.mean(score(cfg, d, TUNE_SEEDS)) for d in DOMAINS}
        rows.append((cfg, w))
        print(f"[{time.time() - t0:5.0f}s] cfg {i:2d} {cfg} -> "
              + " ".join(f"{d} {v:5.1f}" for d, v in w.items()), flush=True)

    csvp = ROOT / "results" / "ezr_tuning.csv"
    with open(csvp, "w") as f:
        f.write(",".join(list(SPACE) + [f"Wins{d.capitalize()}+" for d in DOMAINS]) + "\n")
        for cfg, w in rows:
            f.write(",".join([str(cfg[k]) for k in SPACE] + [f"{w[d]:.2f}" for d in DOMAINS]) + "\n")
    print("wrote", csvp.relative_to(ROOT))

    tune = ezr.Tbl(ezr.csv(str(csvp)))
    ezr.the.update(ezr.the._defaults)
    random.seed(1)
    picked = ezr.acquire(tune, cap=12)
    as_cfg = lambda row: {k: int(row[tune.names.index(k)]) for k in SPACE}
    chosen = as_cfg(min(picked, key=lambda row: ezr.ydist(tune, row)))
    best = as_cfg(min(tune.rows, key=lambda row: ezr.ydist(tune, row)))
    print("ezr pick (12 labels):", chosen, "| best of 41:", best)

    picks = {"default": DEFAULT, "ezr_pick": chosen, "best_of_41": best}
    out = [["Domain", "Setting", "Start", "Few", "Cuts", "Leaf", "MeanWins", "MedianWins", "SameAsDefault"]]
    for d in DOMAINS:
        res = {k: score(c, d, CHECK_SEEDS) for k, c in picks.items()}
        for k, c in picks.items():
            sm = "" if k == "default" else str(same(sorted(res["default"]), sorted(res[k])))
            out.append([d, k, *[str(c[x]) for x in SPACE],
                        f"{st.mean(res[k]):.1f}", f"{st.median(res[k]):.1f}", sm])
            print(f"  {d:9s} {k:10s} mean {st.mean(res[k]):5.1f} median {st.median(res[k]):5.1f} same={sm or '-'}")
    chk = ROOT / "results" / "ezr_tuning_check.csv"
    chk.write_text("\n".join(",".join(x) for x in out) + "\n")
    print("wrote", chk.relative_to(ROOT), f"| total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
