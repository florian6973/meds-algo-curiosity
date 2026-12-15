"""Run a scale-ladder scaling study of Curiosity on the cluster with smstool: plan locally, train on the cluster.

    python scripts/ladder.py plan             # read fetched runs, fit, suggest -> results/ladder/report.html
    python scripts/ladder.py submit           # print the smstool submit commands for the suggestions
    python scripts/ladder.py submit --yes     # submit them

Needs scale-ladder in the environment (see README, "Scaling studies on the cluster"). Runs are the fetched exports of
`ladder_run` (results/<run_id>/export/scaling/run.json); the vocabulary comes from the fetched `curiosity_data` export.
"""

from __future__ import annotations

import argparse
import csv
import math
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "configs/scaling/study.yaml"
RESULTS = ROOT / "results"
RUN_PREFIX = "sl-"  # smstool run names of ladder runs; run ids are <date>-<time>-sl-...-<hex>


def prepared_data() -> Path:
    found = sorted(RESULTS.glob("*/export/data/vocabulary.json"), key=lambda p: p.parent.parent.parent.name)
    if not found:
        sys.exit("no fetched curiosity_data export with data/vocabulary.json under results/: "
                 "smstool submit curiosity_data, then smstool fetch <run>")
    return found[-1].parent  # run ids start with their submission time: the newest preparation


def resolved_study(study_path: Path) -> tuple[dict, Path]:
    study = yaml.safe_load(study_path.read_text(encoding="utf-8"))
    here = study_path.parent
    fam = study["family"]
    fam["base_config"] = str((here / fam["base_config"]).resolve())
    if fam.get("prepared_data") in (None, "auto"):
        fam["prepared_data"] = str(prepared_data())
    else:
        fam["prepared_data"] = str((here / fam["prepared_data"]).resolve())
    study["runs"] = [str(RESULTS / f"*-{RUN_PREFIX}*") if r == "auto" else str((here / r).resolve()) for r in study["runs"]]
    out = (here / study["out"]).resolve()
    study["out"] = str(out)
    return study, out


def plan(args) -> None:
    from scale_ladder.report import build

    study, out = resolved_study(args.study)
    out.mkdir(parents=True, exist_ok=True)
    resolved = out / "study.yaml"
    resolved.write_text(yaml.safe_dump(study, sort_keys=False), encoding="utf-8")
    print(f"prepared data: {study['family']['prepared_data']}")
    r = build(str(resolved), pdf=args.pdf, budget=args.budget)
    n = r["df"]["run"].n_unique() if not r["df"].is_empty() else 0
    print(f"{n} runs, {len(r['problems'])} problem(s), {r['suggestions'].height} suggested run(s) -> {out}/report.html")
    for p in r["problems"]:
        print(f"  [{p.get('severity')}] {p.get('run')}: {p.get('problem')}")


def hours(budget: float, flops_per_second: float) -> str:
    """Wall time for a run: its FLOPs at the given sustained throughput, doubled, plus 30 minutes of setup."""
    seconds = 2 * budget / flops_per_second + 1800
    h = math.ceil(seconds / 3600)
    return f"{h:02d}:00:00"


def submit(args) -> None:
    study, out = resolved_study(args.study)
    suggestions = out / "suggestions.csv"
    if not suggestions.exists():
        sys.exit(f"{suggestions} not found: run `python scripts/ladder.py plan` first")
    rows = list(csv.DictReader(suggestions.open(encoding="utf-8")))
    if not rows:
        print("no suggested runs")
        return
    commands = []
    for row in rows:
        option = study["options"].get(row["option"]) or {}
        width, layers, lr, budget = int(float(row["width"])), int(float(row["layers"])), float(row["lr"]), float(row["run_budget"])
        exponent = f"{budget:.0e}".replace("e+0", "e").replace("e+", "e")  # 1e15, not 1e+15 (slugged to 1e-15)
        name = f"{RUN_PREFIX}{row['option']}-w{width}L{layers}-lr{lr:.1e}-b{exponent}"
        cmd = ["smstool", "submit", "ladder_run", "--name", name, "-m", f"scale-ladder: {row['reason']}",
               "-p", f"hidden={width}", "-p", f"layers={layers}", "-p", f"lr={lr:.6g}", "-p", f"budget={budget:.6g}",
               "-p", f"seed={args.seed}", "-s", f"time={hours(budget, args.flops_per_second)}"]
        if option.get("schedule"):
            cmd += ["-p", f"schedule={option['schedule']}"]
        if args.dry_run:
            cmd.append("--dry-run")
        commands.append(cmd)
    for cmd in commands:
        print(shlex.join(cmd))
    if not args.yes:
        print(f"\n{len(commands)} run(s); add --yes to submit them.")
        return
    for cmd in commands:
        subprocess.run(cmd, cwd=ROOT, check=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", type=Path, default=STUDY)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="read fetched runs, fit and suggest the next runs")
    p.add_argument("--pdf", action="store_true", help="also write report.pdf")
    p.add_argument("--budget", type=float, help="development FLOPs in all (overrides the study's dev_budget)")
    p.set_defaults(func=plan)
    s = sub.add_parser("submit", help="submit the suggested runs with smstool")
    s.add_argument("--yes", action="store_true", help="submit (default: print the commands)")
    s.add_argument("--dry-run", action="store_true", help="pass --dry-run to smstool (show the job scripts)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--flops-per-second", type=float, default=1e13,
                   help="sustained training throughput used to set each job's time limit (default 1e13)")
    s.set_defaults(func=submit)
    a = ap.parse_args(argv)
    a.study = a.study.resolve()
    a.func(a)


if __name__ == "__main__":
    main()
