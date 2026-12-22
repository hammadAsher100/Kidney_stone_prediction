"""Run the 600-per-class proposal, assembly, retraining and evaluation stages."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).parent / "target_600")
    p.add_argument("--project-data", type=Path, default=Path("project_data"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=8, help="Expanded-cohort fine-tuning epochs")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--seed-run", default="seed", help="Completed seed run directory name")
    p.add_argument("--wait-pid", type=int, help="Wait for an already running seed-training process")
    p.add_argument("--skip-e0", action="store_true", help="Skip app checkpoint comparison on a portable runtime")
    args = p.parse_args()
    root = args.root.resolve()
    scripts = Path(__file__).resolve().parent
    if args.wait_pid:
        import psutil
        try:
            psutil.Process(args.wait_pid).wait()
        except psutil.NoSuchProcess:
            pass
    if Path(args.seed_run).name != args.seed_run or args.seed_run in (".", ".."):
        p.error("--seed-run must be a directory name")
    seed_run = root / "runs" / args.seed_run
    seed_best = seed_run / "weights/best.pt"
    if not (seed_run / "run_summary.json").is_file() or not seed_best.is_file():
        p.exit(1, "Seed training has not completed successfully.\n")

    def run(stage: str, command: list[str]) -> None:
        print(f"Starting {stage}", flush=True)
        with (root / f"{stage}.log").open("a", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-u", *command], stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1"})
        if result.returncode:
            raise SystemExit(f"{stage} failed ({result.returncode}); see {root / (stage + '.log')}")
        print(f"Finished {stage}", flush=True)

    if not (root / "proposals/summary.json").is_file():
        run("propose", [str(scripts / "target600_propose.py"), "--seed-dir", str(root / "seed"),
            "--model", str(seed_best), "--project-data", str(args.project_data.resolve()),
            "--out", str(root / "proposals"), "--device", args.device, "--imgsz", str(args.imgsz)])
    if not (root / "expanded/summary.json").is_file():
        run("assemble", [str(scripts / "target600_assemble.py"), "--seed", str(root / "seed"),
            "--proposals", str(root / "proposals"), "--out", str(root / "expanded")])
    final = root / "runs/expanded"
    if not (final / "run_summary.json").is_file():
        if final.exists():
            raise SystemExit(f"Incomplete training run exists at {final}. Preserve it and choose a new root.")
        run("expanded_train", [str(scripts / "train_yolo_seg.py"), "--model", str(seed_best),
            "--data", str(root / "expanded/data.yaml"), "--epochs", str(args.epochs), "--imgsz", str(args.imgsz),
            "--batch", str(args.batch), "--device", args.device, "--project", str(root / "runs"), "--name", "expanded"])
    if not (root / "evaluation/metrics.json").is_file():
        command = [str(scripts / "target600_evaluate.py"), "--model", str(final / "weights/best.pt"),
                   "--data", str(root / "expanded"), "--out", str(root / "evaluation"), "--device", args.device,
                   "--imgsz", str(args.imgsz)]
        run("evaluate", command + ([] if args.skip_e0 else ["--compare-e0"]))
    print(f"Study completed in {root}", flush=True)


if __name__ == "__main__":
    main()
