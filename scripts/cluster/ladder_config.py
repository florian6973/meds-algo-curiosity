"""Write one scale-ladder run's CuriosityConfig: the base config at a shape, learning rate, FLOP budget and schedule.

Mirrors scale-ladder's meds_algorithm family write_config, so a run submitted through smstool has the configuration
the study's planner assumes (it checks the run's parameter and FLOP counts against the base config when reading it).
"""

import argparse
import dataclasses
from pathlib import Path

import yaml

from curiosity_meds.config import CuriosityConfig


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--schedule", default=None)
    a = ap.parse_args(argv)
    base = CuriosityConfig.from_file(a.base)
    schedule = a.schedule or CuriosityConfig.SCHEDULES[0]
    config = dataclasses.replace(base.with_shape(a.hidden, a.layers), learning_rate=a.lr,
                                 train_flops_budget=a.budget, schedule=schedule)
    config.validate()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
    print(f"[ladder] hidden={a.hidden} layers={a.layers} lr={a.lr:g} budget={a.budget:g} schedule={schedule} -> {a.out}")


if __name__ == "__main__":
    main()
