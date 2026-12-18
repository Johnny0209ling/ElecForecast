"""Run one-window verification or development comparisons; no confirmation access."""
import argparse
import importlib.metadata
import json
import platform
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_audit import digest, save_csv
from src.validation_protocol import evaluate_forecast, validate_score_population
from .features import BaselineData, target_index
from .models import MODEL_CATALOG, predict_baseline


def load_inputs(root, cfg):
    protocol_dir = root / cfg["protocol_run"]
    manifest = json.loads((protocol_dir / "manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((protocol_dir / "protocol.json").read_text(encoding="utf-8"))
    audit_dir = root / protocol["audit_run"]
    audit = json.loads((audit_dir / "manifest.json").read_text(encoding="utf-8"))
    def verify():
        for file, sha in manifest["output_sha256"].items():
            if digest(protocol_dir / file) != sha:
                raise ValueError(f"协议输出指纹不一致: {file}")
        if digest(audit_dir / "manifest.json") != manifest["input_audit_manifest_sha256"]:
            raise ValueError("审计版本不匹配")
        if digest(root / protocol["assumptions_file"]) != manifest["assumptions_sha256"]:
            raise ValueError("项目假设已改变，需更新协议")
        for file, sha in audit["outputs_sha256"].items():
            if digest(audit_dir / file) != sha:
                raise ValueError(f"审计输出指纹不一致: {file}")
        for source in audit["sources"].values():
            if digest(root / audit["config"]["data_root"] / source["file"]) != source["sha256"]:
                raise ValueError("原始数据已改变，需重跑审计")
    verify()
    frames = [pd.read_csv(audit_dir / f"standardized/{part}_aligned.csv", parse_dates=["timestamp"]).set_index("timestamp") for part in ["train", "test"]]
    frame = pd.concat(frames).sort_index()
    windows = pd.read_csv(protocol_dir / "windows.csv", parse_dates=["origin"])
    return frame, windows, protocol, verify


def run(config_path, mode="smoke", model_ids=None, window_id=None):
    config_path = Path(config_path).resolve()
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    selected = list(model_ids or cfg["models"])
    if not selected or any(m not in MODEL_CATALOG or m not in cfg["models"] for m in selected):
        raise ValueError("模型清单为空或包含未知模型")
    frame, windows, protocol, verify = load_inputs(root, cfg)
    outer = windows.loc[windows.role.eq("development")]
    if mode == "smoke":
        chosen = window_id or "development_20200601"
        outer = outer.loc[outer.window_id.eq(chosen)]
    elif window_id:
        raise ValueError("正式开发比较必须覆盖全部开发窗口，不允许选有利日期")
    if outer.empty:
        raise ValueError("没有匹配的开发窗口")
    training = dict(cfg["training"])
    if mode == "smoke":
        training["history_days"] = 28
    data = BaselineData(frame, training)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    out = root / cfg["output_root"] / run_id
    if out.resolve().is_relative_to((root / "数据").resolve()):
        raise ValueError("输出不得写入原始数据目录")
    out.mkdir(parents=True)
    scores, predictions, daily_rows, search_rows, failures, fit_records = [], [], [], [], [], []
    started = time.perf_counter()
    for row in outer.itertuples():
        for name in selected:
            grid = [dict(p) for p in cfg["models"][name]]
            if mode == "smoke":
                grid = grid[:1]
                for params in grid:
                    if "n_estimators" in params:
                        params["n_estimators"] = 20
                    if "iterations" in params:
                        params["iterations"] = 20
            try:
                if len(grid) > 1:
                    inner = windows.loc[windows.parent_window_id.eq(row.window_id)].sort_values("origin")
                    if len(inner) != len(protocol["inner_offsets_days"]):
                        raise ValueError("内层窗口数不匹配")
                    means = []
                    for param_id, params in enumerate(grid):
                        errors = []
                        for task in inner.itertuples():
                            pred, meta = predict_baseline(name, data, task.origin, params, cfg["seed"], cfg["threads"])
                            truth = frame.load_kw.reindex(pred.index)
                            metrics, _ = evaluate_forecast(truth, pred)
                            errors.append(metrics["RMSE"])
                            search_rows.append({"model_id": name, "outer_window_id": row.window_id,
                                                "inner_window_id": task.window_id, "param_id": param_id,
                                                "parameters": json.dumps(params), **metrics})
                            fit_records.append({"window_id": task.window_id, "stage": "inner", **meta})
                        means.append(float(np.mean(errors)))
                    best = int(np.argmin(means))
                else:
                    best = 0
                params = grid[best]
                pred, meta = predict_baseline(name, data, row.origin, params, cfg["seed"], cfg["threads"])
                metrics, daily = evaluate_forecast(frame.load_kw.reindex(pred.index), pred)
                scores.append({"model_id": name, "window_id": row.window_id, "origin": row.origin,
                               "parameters": json.dumps(params), "seconds": meta["seconds"], **metrics})
                predictions.append(pd.DataFrame({"window_id": row.window_id, "model_id": name, "timestamp": pred.index,
                                                 "actual_load_kw": frame.load_kw.reindex(pred.index).to_numpy(), "predicted_load_kw": pred.to_numpy()}))
                daily["model_id"], daily["window_id"] = name, row.window_id
                daily_rows.append(daily)
                fit_records.append({"window_id": row.window_id, "stage": "outer", **meta})
                print(f"{mode} {row.window_id} {name}: OK", flush=True)
            except Exception as exc:
                failures.append({"model_id": name, "window_id": row.window_id, "exception": type(exc).__name__, "detail": str(exc)})
                print(f"{mode} {row.window_id} {name}: FAILED {type(exc).__name__}: {exc}", flush=True)
    score_frame = pd.DataFrame(scores)
    if scores:
        save_csv(score_frame, out / "scores.csv")
        save_csv(pd.concat(predictions, ignore_index=True), out / "predictions.csv")
        save_csv(pd.concat(daily_rows, ignore_index=True), out / "daily_extrema.csv")
    save_csv(pd.DataFrame(search_rows), out / "parameter_search.csv")
    (out / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "fit_records.json").write_text(json.dumps(fit_records, ensure_ascii=False, indent=2), encoding="utf-8")
    expected_pairs = len(outer) * len(selected)
    complete = not failures and len(scores) == expected_pairs
    if complete:
        validate_score_population(score_frame, outer.window_id.tolist())
    if complete and mode == "development":
        summary = score_frame.groupby("model_id").agg(mean_window_RMSE=("RMSE", "mean"), mean_window_MAE=("MAE", "mean"), mean_window_WAPE_pct=("WAPE_pct", "mean"), worst_window_RMSE=("RMSE", "max"))
        daily = pd.concat(daily_rows, ignore_index=True)
        extrema = daily.loc[daily.complete_actual_day].groupby("model_id")[["max_abs_error_kw", "min_abs_error_kw", "max_time_error_min", "min_time_error_min"]].mean()
        summary = summary.join(extrema).sort_values(["mean_window_RMSE", "mean_window_WAPE_pct"])
        save_csv(summary, out / "development_summary.csv", index=True)
    verify()
    versions = {}
    for name in ["numpy", "pandas", "scikit-learn", "lightgbm", "xgboost", "catboost", "statsmodels"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    manifest = {"mode": mode, "purpose": "execution_verification_not_accuracy_comparison" if mode == "smoke" else "development_comparison",
                "complete": complete, "expected_model_window_pairs": expected_pairs, "successful_pairs": len(scores),
                "models": selected, "effective_training": training, "config": cfg, "config_sha256": digest(config_path),
                "protocol_run": cfg["protocol_run"], "seed": cfg["seed"], "threads": cfg["threads"],
                "source_hashes_unchanged": True, "seconds": time.perf_counter() - started,
                "python": platform.python_version(), "versions": versions,
                "code_sha256": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
                "output_sha256": {p.name: digest(p) for p in out.iterdir() if p.is_file()}}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out, flush=True)
    if not complete:
        raise RuntimeError(f"存在失败任务，不生成正式排名。详见{out / 'failures.json'}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--mode", choices=["smoke", "development"], default="smoke")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_CATALOG))
    parser.add_argument("--window")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(MODEL_CATALOG, ensure_ascii=False, indent=2))
    else:
        run(args.config, args.mode, args.models, args.window)
