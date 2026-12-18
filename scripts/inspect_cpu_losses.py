"""Read-only diagnostics of recorded CPU training curves; no model selection."""
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def inspect(stamp):
    root = Path(__file__).resolve().parents[1]
    base = root / "outputs/baseline_experiments"
    group = base / "_comparisons" / stamp
    local = timezone(timedelta(hours=8))
    now = datetime.now(local).strftime("%Y%m%dT%H%M%S%z")
    dest = group / f"loss_diagnostics_{now}"
    dest.mkdir()
    windows = pd.read_csv(group / f"windows_{stamp}.csv").window_id.tolist()
    names = ["lightgbm", "xgboost", "catboost"]
    records, statistical, all_curves = [], [], {}
    for name in names:
        all_curves[name] = []
        for window in windows:
            folder = base / name / stamp
            curve = pd.read_csv(folder / f"loss_{window}_{stamp}.csv")
            meta = json.loads((folder / f"metrics_{window}_{stamp}.json").read_text(encoding="utf-8"))
            if curve.iteration.tolist() != list(range(1, 1001)) or meta["fit"]["actual_iterations"] != 1000:
                raise ValueError("Incomplete recorded training")
            values = curve[["train_rmse_kw", "development_rmse_kw"]].to_numpy()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite training history")
            best = curve.loc[curve.development_rmse_kw.idxmin()]
            first, last = curve.iloc[0], curve.iloc[-1]
            records.append({"model": name, "window": window, "iterations": len(curve),
                "train_first_kw": first.train_rmse_kw, "train_final_kw": last.train_rmse_kw,
                "development_first_kw": first.development_rmse_kw, "development_final_kw": last.development_rmse_kw,
                "diagnostic_min_development_kw": best.development_rmse_kw,
                "diagnostic_min_iteration": int(best.iteration),
                "final_vs_min_increase_pct": (last.development_rmse_kw / best.development_rmse_kw - 1) * 100,
                "used_for_model_selection": False})
            all_curves[name].append(values)
    results = pd.DataFrame(records)
    results.to_csv(dest / f"boosting_loss_diagnostics_{now}.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        stack = np.stack(all_curves[name])
        for column, label, color in [(0, "Training", "#2166ac"), (1, "Development (evaluation only)", "#d66000")]:
            ax.plot(np.arange(1,1001), stack[:, :, column].mean(axis=0), label=label, color=color)
        ax.set(title=name, xlabel="Boosting round")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Mean of 30 window RMSEs (kW), raw outputs")
    fig.suptitle("All 30 development windows: recorded 1000-round training histories")
    fig.tight_layout()
    fig.savefig(dest / f"all_windows_mean_loss_{now}.png", dpi=145)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12,4.3), sharex=True)
    for ax, window in zip(axes, [windows[0], windows[-1]]):
        curve = pd.read_csv(base / "lightgbm" / stamp / f"loss_{window}_{stamp}.csv")
        ax.plot(curve.iteration, curve.train_rmse_kw, color="#2166ac", label="Training")
        ax.plot(curve.iteration, curve.development_rmse_kw, color="#d66000", label="Development (evaluation only)")
        ax.set(title="LightGBM: " + window.removeprefix("development_"), xlabel="Boosting round", ylabel="Raw-output RMSE (kW)")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Predeclared first and last windows: generalization varies across origins")
    fig.tight_layout()
    fig.savefig(dest / f"lightgbm_first_last_loss_{now}.png", dpi=145)
    plt.close(fig)
    for window in windows:
        folder = base / "sarimax_fourier" / stamp
        meta = json.loads((folder / f"metrics_{window}_{stamp}.json").read_text(encoding="utf-8"))
        curve = pd.read_csv(folder / f"loss_{window}_{stamp}.csv")
        statistical.append({"window":window,"converged":meta["fit"]["converged"],
                            "iterations":meta["fit"]["actual_iterations"],
                            "objective_first":curve.negative_loglik_per_grid_point.iloc[0],
                            "objective_final":curve.negative_loglik_per_grid_point.iloc[-1]})
    sar = pd.DataFrame(statistical)
    sar.to_csv(dest / f"sarimax_loss_diagnostics_{now}.csv", index=False, encoding="utf-8-sig")
    report = {"diagnostic_only_no_selection_or_refitting":True,
              "boosting_curves_checked":len(results), "finite_values_and_exact_1000_rounds":True,
              "sarimax_converged_windows":int(sar.converged.sum()),
              "sarimax_min_iterations":int(sar.iterations.min()), "sarimax_max_iterations":int(sar.iterations.max()),
              "by_model":{}}
    for name,g in results.groupby("model"):
        report["by_model"][name] = {"windows":len(g),"training_final_below_first":int((g.train_final_kw<g.train_first_kw).sum()),
            "development_final_below_first":int((g.development_final_kw<g.development_first_kw).sum()),
            "final_development_over_10pct_above_own_curve_min":int((g.final_vs_min_increase_pct>10).sum()),
            "mean_train_first_kw":float(g.train_first_kw.mean()), "mean_train_final_kw":float(g.train_final_kw.mean()),
            "mean_development_first_kw":float(g.development_first_kw.mean()), "mean_development_final_kw":float(g.development_final_kw.mean())}
    (dest / f"diagnostics_{now}.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(str(dest))
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print(results.loc[results.window.isin([windows[0],windows[-1]])].to_string(index=False))


if __name__ == "__main__":
    inspect(sys.argv[1])
