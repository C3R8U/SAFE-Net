"""Run shot studies, ablations, or held-out sensitivity sweeps."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from safenet.config import load_config


def settings(group, shots, dataset_name):
    """Return named cells with the phase used to score each cell."""
    if group == "main":
        return [(f"{shot}shot", "F", shot, [], "test") for shot in shots]
    if group == "ablation":
        return [(name, name, 5, [], "test") for name in "ABCDEF"]
    if group == "prototype":
        return [
            (f"{shot}shot_{name}", name, shot, [], "test")
            for shot in shots for name in ("F", "static")
        ]
    if dataset_name != "fsod":
        raise ValueError("Use FSOD base validation for the primary sensitivity grid")
    alpha = [(f"alpha_{value / 10:.1f}", "F", 5, ["--alpha", str(value / 10)], "validation")
             for value in range(1, 10)]
    gamma = [(f"gamma_{value:.1f}", "F", 5, ["--gamma", str(value)], "validation")
             for value in (0, 0.5, 1, 2)]
    return alpha + gamma


def commands(args, seed, cell):
    name, variant, shots, extra, phase = cell
    root = args.output / name / str(seed)
    base = [sys.executable, "-m", "safenet.run"]
    controls = [
        "--config", str(args.config), "--variant", variant, "--shots", str(shots),
        "--seed", str(seed), "--device", args.device, *extra,
    ]
    training = root / "train"
    inference = root / phase
    return [
        [*base, "train", *controls, "--output", str(training)],
        [*base, "evaluate", *controls, "--phase", phase, "--checkpoint",
         str(training / "checkpoint.pt"), "--output", str(inference)],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["main", "ablation", "prototype", "sensitivity"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execute", action="store_true", help="Run the printed commands")
    args = parser.parse_args()
    cfg = load_config(args.config)
    cells = settings(args.group, cfg["protocol"]["shots"], cfg["dataset"]["name"])
    runs = [(seed, cell, commands(args, seed, cell)) for cell in cells for seed in cfg["protocol"]["seeds"]]
    if not args.execute:
        print(json.dumps([cmd for _, _, jobs in runs for cmd in jobs], indent=2))
        return
    from safenet.metrics import aggregate_seeds
    scores = {cell[0]: {} for cell in cells}
    for seed, cell, jobs in runs:
        for job in jobs:
            subprocess.run(job, check=True)
        metrics = args.output / cell[0] / str(seed) / cell[4] / "seed_metrics.json"
        scores[cell[0]].update(json.loads(metrics.read_text(encoding="utf-8")))
    report = {
        "seed_scores": scores,
        "summary": {name: aggregate_seeds(results) for name, results in scores.items()},
    }
    with (args.output / "suite_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
