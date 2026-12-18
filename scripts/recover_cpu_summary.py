"""Recover completed CPU fits after the model-ID-only summary bug, without refitting."""
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.cpu_experiment import LOCAL, paths_for, summarize, task_valid
from baselines.cpu_logging import write_json
from baselines.run import load_inputs
from src.data_audit import digest
import pandas as pd


def recover(stamp):
    base = ROOT / "outputs/baseline_experiments"
    group = base / "_comparisons" / stamp
    manifest_path = group / f"manifest_{stamp}.json"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = m["configuration"]
    snapshot = group / f"source_snapshot_{stamp}"
    differences = []
    for file, original in m["code_sha256"].items():
        if digest(snapshot / file) != original:
            raise ValueError(f"Original source snapshot changed: {file}")
        current = digest(ROOT / file)
        if current != original:
            if file != "baselines/cpu_experiment.py":
                raise ValueError(f"Unexpected training code change: {file}")
            old = (snapshot / file).read_text(encoding="utf-8")
            before = '                predictions.append(pd.read_csv(p["prediction"]))'
            after = '                prediction = pd.read_csv(p["prediction"])\n                prediction["model_id"] = name\n                predictions.append(prediction)'
            if old.count(before) != 1 or old.replace(before, after) != (ROOT / file).read_text(encoding="utf-8"):
                raise ValueError("Source diff must contain only the model-ID summary fix")
            differences.append({"file": file, "original_sha256": original, "current_sha256": current})
    if digest(ROOT / "baselines/config_cpu_run.json") != m["config_sha256"]:
        raise ValueError("Training configuration changed")
    _, all_windows, _, verify = load_inputs(ROOT, cfg)
    windows = all_windows.loc[all_windows.role.eq("development")].sort_values("origin")
    count, points, curves = 0, 0, 0
    recalculated = {}
    for name in cfg["models"]:
        recalculated[name] = []
        for window in windows.window_id:
            p = paths_for(base, name, stamp, window)
            if not task_valid(p):
                raise ValueError(f"Missing or corrupt fit: {name} {window}")
            q = json.loads(p["metrics"].read_text(encoding="utf-8"))
            if q["seed"] != 42 or q["device"] != "cpu" or q["parameters"] != cfg["models"][name]:
                raise ValueError("Inconsistent task configuration")
            with p["prediction"].open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != 960:
                raise ValueError("Incomplete prediction grid")
            valid = []
            for row in rows:
                prediction = float(row["predicted_load_kw"])
                if not math.isfinite(prediction) or prediction < 0:
                    raise ValueError("Invalid prediction")
                if row["actual_load_kw"]:
                    actual = float(row["actual_load_kw"])
                    if math.isfinite(actual):
                        valid.append((actual, prediction))
            rmse = math.sqrt(sum((a-b)**2 for a,b in valid)/len(valid))
            if not math.isclose(rmse, q["score"]["RMSE"], rel_tol=1e-10, abs_tol=1e-7):
                raise ValueError("Independently recomputed task RMSE differs")
            recalculated[name].append(rmse)
            if name in ["lightgbm", "xgboost", "catboost"]:
                with (p["folder"] / f"loss_{window}_{stamp}.csv").open(encoding="utf-8-sig", newline="") as f:
                    loss = list(csv.DictReader(f))
                if [int(r["iteration"]) for r in loss] != list(range(1,1001)) or q["fit"]["actual_iterations"] != 1000:
                    raise ValueError("Fixed 1000-round budget violated")
                curves += 1
            if name == "sarimax_fourier" and not q["fit"]["converged"]:
                raise ValueError("SARIMAX failed to converge")
            count += 1
            points += len(rows)
    if count != 240 or len(windows) != 30:
        raise ValueError("Expected all 240 tasks")
    original_manifest = group / f"manifest_before_summary_recovery_{stamp}.json"
    if not original_manifest.exists():
        original_manifest.write_bytes(manifest_path.read_bytes())
    summary = summarize(base, group, cfg, stamp, windows)
    if summary is None:
        raise ValueError("Incomplete comparison")
    for name, values in recalculated.items():
        if not math.isclose(sum(values)/len(values), summary.loc[name,"mean_window_RMSE"], rel_tol=1e-10):
            raise ValueError("Independently recomputed summary RMSE differs")
    verify()
    recovery_time = datetime.now(LOCAL).isoformat()
    record = {"status": "completed", "run_id": stamp, "recovered_local": recovery_time,
              "reason": "All fits completed; summary failed with KeyError model_id. Added directory-derived model ID during CSV loading.",
              "refitted_tasks": 0, "verified_tasks": count, "verified_prediction_rows": points,
              "verified_1000_round_curves": curves, "original_source_snapshot_hashes_verified": True,
              "training_config_and_input_fingerprints_verified": True, "independent_task_and_summary_RMSE_verified": True,
              "postprocessing_source_changes": differences, "recovery_script_sha256": digest(Path(__file__))}
    write_json(group / f"summary_recovery_{stamp}.json", record)
    m.update(status="completed", completed_tasks=count, failed_tasks=0,
             training_finished_local="2026-12-16T00:08:18+08:00", finished_local=recovery_time,
             source_hashes_unchanged=False, original_training_sources_preserved_in_snapshot=True,
             postprocessing_recovery=f"summary_recovery_{stamp}.json")
    write_json(manifest_path, m)
    write_json(group / f"progress_{stamp}.json", {"status":"completed", "run_id":stamp, "completed":count,
               "failed":0, "expected":240, "updated_local":recovery_time, "summary_recovered_without_refitting":True})
    with (group / f"console_{stamp}.log").open("a",encoding="utf-8") as f:
        f.write(f"{recovery_time} FINISH completed; summary recovered without refitting; verified {count} tasks\n")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    print(summary[["mean_window_RMSE", "mean_window_WAPE_pct"]].to_string())


if __name__ == "__main__":
    recover(sys.argv[1])
