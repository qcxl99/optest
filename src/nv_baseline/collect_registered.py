"""Run a portable baseline registration against an existing source checkout."""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--ops")
    parser.add_argument("--reference-chip", help="override the registered NVIDIA chip for this collection")
    parser.add_argument("--device", help="one physical card; otherwise respect CUDA_VISIBLE_DEVICES")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true", help="print resolved wiring without a GPU")
    action.add_argument("--check", action="store_true", help="run the collector's recipe smoke")
    args = parser.parse_args()
    with (ROOT / ".github/configs/baseline_repos.yaml").open() as stream:
        config = yaml.safe_load(stream)
    entry = config["repos"].get(args.repo, {})
    if not entry.get("portable_entry"):
        parser.error(f"{args.repo} has no portable baseline registration")
    checkout = args.checkout.resolve()
    recipes = checkout / entry["ops_dir"]
    if not recipes.is_dir():
        parser.error(f"recipe directory does not exist: {recipes}")
    if args.device and not args.device.isdecimal():
        parser.error("--device must be one physical card index")
    reference = args.reference_chip or entry["reference_chip"]
    output = (args.output or Path(entry["output"])).resolve()
    command = [sys.executable, str(Path(__file__).with_name("collect_baseline_nvidia.py")),
               "--ops-dir", str(recipes), "--output", str(output),
               "--reference-chip", reference, "--mode", "full"]
    if args.check:
        command.append("--check")
    if args.ops:
        command.extend(("--ops", args.ops))
    if args.report_dir:
        command.extend(("--report-dir", str(args.report_dir.resolve())))
    if args.plan:
        print(json.dumps({"repo": f"{entry.get('org', config['org'])}/{args.repo}",
                          "ref": entry["default_branch"], "device": args.device,
                          "command": command}, indent=2))
        return 0

    if args.device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    sys.path.insert(0, str(checkout))
    problems = []
    if not shutil.which("ncu"):
        problems.append("Nsight Compute (ncu) is not on PATH")
    try:
        import cv2
        import torch

        from adapters.opencv_cuda import load_bridge

        cv2.getBuildInformation()
        if not torch.version.cuda or torch.version.hip or not torch.cuda.is_available():
            problems.append("an NVIDIA CUDA device and CUDA Torch build are required")
        elif torch.cuda.get_device_name(0) != f"NVIDIA {reference}":
            problems.append(f"active device {torch.cuda.get_device_name(0)!r} does not match "
                            f"configured reference {reference!r}")
        try:
            load_bridge()
        except RuntimeError as error:
            problems.append(f"{error}; build with the CUDA Toolkit and OpenCV core+cudaarithm SDK")
    except ImportError as error:
        problems.append(f"CPU OpenCV and CUDA Torch are required: {error}")
    if problems:
        parser.error("portable baseline preflight:\n  " + "\n  ".join(problems))
    if __package__:
        from .collect_baseline_nvidia import _discover_ops
    else:
        from collect_baseline_nvidia import _discover_ops

    with (checkout / "conf/operators.yaml").open() as stream:
        available = {op["id"] for op in yaml.safe_load(stream)["ops"]}
    selected = {op.strip() for op in args.ops.split(",")} if args.ops else available
    discovered = dict(_discover_ops(recipes))
    missing = selected - (available & discovered.keys())
    if missing:
        parser.error(f"requested operators without usable recipes: {', '.join(sorted(missing))}")
    status = subprocess.run(command, check=False, env={**os.environ, "BASELINE_TASK_EXIT": "1"}).returncode
    if status or args.check:
        return status
    try:
        report = json.loads(output.read_text())
        for name in sorted(selected):
            recipe = discovered[name]
            records = report.get(name, {}).get("shapes", {})
            for binding in recipe.grid():
                for dtype in recipe.DTYPES:
                    config = recipe.config(binding, dtype)
                    if config is None:
                        continue
                    key = str(recipe.key_shape(binding))
                    record = records.get(key, {}).get(str(dtype), {})
                    latency = record.get("latency_ms", 0)
                    if record.get("config") != config or not math.isfinite(latency) or latency <= 0:
                        raise ValueError(f"missing measurement: {name}/{key}/{dtype}")
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"Incomplete collection (do not publish {output}): {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
