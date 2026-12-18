"""Timestamped, flushable artifacts for long CPU experiments."""
import csv
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def write_json(path, value):
    def clean(x):
        if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)): return [clean(v) for v in x]
        if isinstance(x, float) and not math.isfinite(x): return None
        if hasattr(x, "item"): return clean(x.item())
        return x
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class FitLog:
    def __init__(self, directory, window_id, stamp, interval=100):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix = f"{window_id}_{stamp}"
        self.window_id = window_id
        self.text_path = self.directory / f"fit_{self.prefix}.log"
        self.curve_path = self.directory / f"loss_{self.prefix}.csv"
        self.interval = interval
        self.started = time.perf_counter()
        self.text = self.text_path.open("a", encoding="utf-8", buffering=1)
        self.curve = None
        self.writer = None

    def message(self, value):
        self.text.write(f"{time.perf_counter()-self.started:.3f}s {value}\n")
        self.text.flush()

    def record(self, iteration, train=None, development=None, objective=None):
        if self.curve is None:
            self.curve = self.curve_path.open("w", encoding="utf-8-sig", newline="")
            self.writer = csv.writer(self.curve)
            self.writer.writerow(["iteration", "train_rmse_kw", "development_rmse_kw", "negative_loglik_per_grid_point", "elapsed_seconds"])
        self.writer.writerow([iteration, train, development, objective, time.perf_counter()-self.started])
        self.curve.flush()
        if iteration == 1 or iteration % self.interval == 0:
            self.message(f"iteration={iteration} train_rmse={train} development_rmse={development} nll={objective}")

    def close(self):
        if self.curve is not None: self.curve.close()
        self.text.close()


def plot_fit(log, model_id):
    if not log.curve_path.exists(): return None
    d = pd.read_csv(log.curve_path)
    fig, ax = plt.subplots(figsize=(9, 4))
    if d.train_rmse_kw.notna().any():
        ax.plot(d.iteration, d.train_rmse_kw, label="Training RMSE (raw model output)")
        ax.plot(d.iteration, d.development_rmse_kw, label="Development RMSE (evaluation only)")
        ax.set_ylabel("RMSE (kW)")
    else:
        ax.plot(d.iteration, d.negative_loglik_per_grid_point, label="Optimizer objective")
        ax.set_ylabel("Negative log-likelihood / grid point (standardized target)")
    ax.set(title=f"{model_id}: {log.window_id}", xlabel="Iteration")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = log.directory / f"loss_{log.prefix}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_forecast(actual, predicted, path, title):
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(actual.index, actual, linewidth=.9, label="Observed")
    ax.plot(predicted.index, predicted, linewidth=.9, alpha=.8, label="Predicted")
    ax.set(title=title, ylabel="Load (kW)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
