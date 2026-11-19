"""Shared helpers: config, step plan, tag names, git calls."""
import json, re, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG_RE = re.compile(r"^treatment(\d+)-trial(\d+)-domain(\d+)-skill(\d+)$")


def pfx(prefix):
    """Experiment prefix as a name part: "" (default experiment) or "<prefix>/"."""
    return f"{prefix.strip('/')}/" if prefix else ""


def tag_re(prefix=""):
    return re.compile("^" + re.escape(pfx(prefix)) + TAG_RE.pattern[1:])


def load_config():
    return json.loads((ROOT / "config.json").read_text())


def load_steps():
    return json.loads((ROOT / "prompts" / "steps.json").read_text())


def tag_name(t, r, d, s, prefix=""):
    return f"{pfx(prefix)}treatment{t}-trial{r}-domain{d}-skill{s}"


def branch_name(t, r, prefix=""):
    return f"{pfx(prefix)}treatment{t}-trial{r}"


def plan(cfg, steps):
    """Yield (domain_idx, step_idx, domain_key, skill_label, asks) in run order."""
    for d, key in enumerate(cfg["domain_order"], 1):
        for s, step in enumerate(steps["domains"][key]["steps"], 1):
            yield d, s, key, step["skill"], step["asks"]


def load_rules():
    return json.loads((ROOT / "prompts" / "rules.json").read_text())


def git(*args, cwd=ROOT, check=True):
    p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{p.stderr}")
    return p.stdout.strip()
