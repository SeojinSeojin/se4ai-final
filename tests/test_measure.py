"""Build a tiny git repo with a base branch and step tags, then check measure()."""
import subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "harness"))
from measure import measure

CFG = {"domain_order": ["marketing", "telco", "nasa93"],
       "treatments": {"2": {"base": "base-plain"}}}
STEPS = {"domains": {"marketing": {"steps": [{"skill": k, "asks": ["?"]} for k in ["remember", "guess", "certify"]]}}}


def sh(cwd, *args):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


def commit_tag(repo, tag, files):
    for name, text in files.items():
        (repo / name).write_text(text)
    sh(repo, "git", "add", "-A")
    sh(repo, "git", "commit", "-qm", tag, "--allow-empty")
    sh(repo, "git", "tag", tag)


def test_new_loc_per_step(tmp_path):
    repo = tmp_path
    sh(repo, "git", "init", "-q", "-b", "base-plain")
    sh(repo, "git", "config", "user.email", "t@t")
    sh(repo, "git", "config", "user.name", "t")
    (repo / "data.csv").write_text("a,b\n1,2\n")
    sh(repo, "git", "add", "-A"); sh(repo, "git", "commit", "-qm", "base")
    sh(repo, "git", "switch", "-q", "-c", "treatment2-trial1")
    commit_tag(repo, "treatment2-trial1-domain1-skill1", {"lib.py": "a=1\nb=2\nc=3\n"})
    commit_tag(repo, "treatment2-trial1-domain1-skill2", {"lib.py": "a=1\nb=22\nc=3\n", "d2.py": "x=1\n"})
    commit_tag(repo, "treatment2-trial1-domain1-skill3", {"notes.txt": "not code\n"})

    rows = measure(cwd=repo, cfg=CFG, steps=STEPS)
    assert [r["new_loc"] for r in rows] == [3, 2, 0]   # modified line counts as new
    assert rows[0]["pct_of_trial"] == 60.0
    assert rows[1]["skill"] == "guess"


def test_plan_order_and_numbering():
    from common import plan
    cfg = {"domain_order": ["a", "b"]}
    steps = {"domains": {"a": {"steps": [{"skill": "remember", "asks": ["x"]}, {"skill": "guess", "asks": ["y"]}]},
                         "b": {"steps": [{"skill": "remember+guess", "asks": ["x", "y"]}]}}}
    got = [(d, s, skill) for d, s, _, skill, _ in plan(cfg, steps)]
    assert got == [(1, 1, "remember"), (1, 2, "guess"), (2, 1, "remember+guess")]


def test_prefix_keeps_experiments_apart(tmp_path):
    repo = tmp_path
    sh(repo, "git", "init", "-q", "-b", "base-plain")
    sh(repo, "git", "config", "user.email", "t@t")
    sh(repo, "git", "config", "user.name", "t")
    sh(repo, "git", "commit", "-qm", "base", "--allow-empty")
    sh(repo, "git", "switch", "-q", "-c", "treatment2-trial1")
    commit_tag(repo, "treatment2-trial1-domain1-skill1", {"a.py": "a=1\n"})
    sh(repo, "git", "switch", "-q", "-c", "exp2/treatment2-trial1", "base-plain")
    commit_tag(repo, "exp2/treatment2-trial1-domain1-skill1", {"b.py": "b=1\nb=2\n"})

    plain = measure(cwd=repo, cfg=CFG, steps=STEPS)
    exp2 = measure(cwd=repo, cfg=CFG, steps=STEPS, prefix="exp2")
    assert [(r["tag"], r["new_loc"]) for r in plain] == [("treatment2-trial1-domain1-skill1", 1)]
    assert [(r["tag"], r["new_loc"]) for r in exp2] == [("exp2/treatment2-trial1-domain1-skill1", 2)]
