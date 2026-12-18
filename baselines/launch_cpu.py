"""Set process-start seeds/thread limits before importing numerical libraries in worker."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config_cpu_run.json"))
    parser.add_argument("--resume")
    parser.add_argument("--run-id")
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    env = os.environ.copy()
    env.update(PYTHONHASHSEED=str(cfg["seed"]), CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        env[key] = str(cfg["threads"])
    command = [sys.executable, "-m", "baselines.cpu_experiment", "--config", str(args.config.resolve())]
    if args.resume: command.extend(["--resume", args.resume])
    if args.run_id: command.extend(["--run-id", args.run_id])
    if args.check_config: command.append("--check-config")
    raise SystemExit(subprocess.call(command, cwd=Path(__file__).resolve().parents[1], env=env))
