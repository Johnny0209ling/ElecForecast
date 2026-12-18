"""Eight declared baselines; missing dependencies fail explicitly, never substitute."""
import time
import warnings

import numpy as np
import pandas as pd

from .features import target_index

MODEL_CATALOG = {
    "seasonal_day": {"level": "L0 周期规则", "family": "rule", "description": "重复起点前一天96点，全部十天使用同一日形状"},
    "seasonal_week": {"level": "L0 周期规则", "family": "rule", "description": "回溯到起点前同星期同槽，第8—10天也不使用预测期真值"},
    "multiweek_mean": {"level": "L0 周期规则", "family": "rule", "description": "最近四周同星期同槽均值"},
    "ridge": {"level": "L1 线性回归", "family": "tabular", "description": "统一表格特征，训练集标准化，L2正则线性模型"},
    "lightgbm_fixed": {"level": "L2 开发参考", "family": "tabular", "description": "预先固定参数的LightGBM参考；与调参强对照分开"},
    "lightgbm": {"level": "L2 强机器学习", "family": "tabular", "description": "统一表格特征的LightGBM"},
    "xgboost": {"level": "L2 强机器学习", "family": "tabular", "description": "统一表格特征的XGBoost"},
    "catboost": {"level": "L2 强机器学习", "family": "tabular", "description": "统一表格特征的CatBoost"},
    "sarimax_fourier": {"level": "L3 传统时序", "family": "sequence", "description": "SARIMAX误差+日/周Fourier+天气/工单；非完整96阶季节状态模型"},
}


def tabular_estimator(name, parameters, seed, threads):
    if name == "lightgbm_fixed":
        name = "lightgbm"
    if name == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), Ridge(**parameters))
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**parameters, random_state=seed, n_jobs=threads, verbosity=-1, deterministic=True, force_col_wise=True)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(**parameters, objective="reg:squarederror", tree_method="hist", random_state=seed, n_jobs=threads, reg_lambda=10)
    if name == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**parameters, random_seed=seed, thread_count=threads, loss_function="RMSE", verbose=False, allow_writing_files=False)
    raise ValueError(name)


def sequence_covariates(data, idx):
    X = data.covariates(idx).drop(columns=["slot", "weekday", "month", "slot_sin", "slot_cos", "week_sin", "week_cos"])
    # Absolute timestamps ensure train/future phase alignment.
    slots = idx.asi8 / (15 * 60_000_000_000)
    for label, period, harmonics in [("daily", 96, 4), ("weekly", 672, 3)]:
        for k in range(1, harmonics + 1):
            X[f"{label}_sin{k}"] = np.sin(2 * np.pi * k * slots / period)
            X[f"{label}_cos{k}"] = np.cos(2 * np.pi * k * slots / period)
    return X


def sarimax_forecast(data, origin, parameters):
    from sklearn.preprocessing import StandardScaler
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    origin = pd.Timestamp(origin)
    frame = data.frame.loc[(data.frame.index < origin) & (data.frame.index >= origin - pd.Timedelta(days=data.training["history_days"]))]
    idx = target_index(origin)
    train_X = sequence_covariates(data, frame.index)
    test_X = sequence_covariates(data, idx)
    keep = train_X.std().gt(1e-8)
    scaler = StandardScaler().fit(train_X.loc[:, keep])
    train_X = scaler.transform(train_X.loc[:, keep])
    test_X = scaler.transform(test_X.loc[:, keep])
    y = frame.load_kw.to_numpy()
    center, scale = float(np.nanmean(y)), max(float(np.nanstd(y)), 1)
    # Kalman filter handles missing endogenous observations; never fabricate labels.
    model = SARIMAX((y - center) / scale, exog=train_X, order=(parameters["ar_order"], 0, 0),
                    seasonal_order=(0, 0, 0, 0), trend="c", enforce_stationarity=True, enforce_invertibility=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = model.fit(disp=False, maxiter=parameters.get("maxiter", 200))
    if not fitted.mle_retvals.get("converged", False):
        raise RuntimeError("SARIMAX未收敛；此任务失败，不能作为有效成绩")
    pred = np.asarray(fitted.forecast(steps=960, exog=test_X)) * scale + center
    return pred, {"training_points": int(np.isfinite(y).sum()), "training_start": str(frame.index.min()),
                  "training_end": str(frame.index.max()), "converged": True,
                  "warnings": [type(w.message).__name__ + ": " + str(w.message) for w in caught]}


def _predict_baseline(name, data, origin, parameters=None, seed=42, threads=4):
    if name not in MODEL_CATALOG:
        raise ValueError(f"未知baseline: {name}")
    params = dict(parameters or {})
    origin = pd.Timestamp(origin)
    idx = target_index(origin)
    tic = time.perf_counter()
    meta = {"model_id": name, "level": MODEL_CATALOG[name]["level"], "parameters": params}
    if name == "seasonal_day":
        h = data.history(origin)
        ref = origin - pd.Timedelta(days=1) + pd.to_timedelta((idx.hour * 4 + idx.minute // 15) * 15, unit="min")
        pred = h.reindex(ref).to_numpy()
    elif name in ["seasonal_week", "multiweek_mean"]:
        pred = data.week_references(origin, params.get("weeks", 4) if name == "multiweek_mean" else 1).mean(axis=0)
    elif name == "sarimax_fourier":
        pred, details = sarimax_forecast(data, origin, params)
        meta.update(details)
    else:
        X, y = data.training_data(origin)
        V = data.features(origin)
        model = tabular_estimator(name, params, seed, threads)
        model.fit(X, y)
        pred = model.predict(V)
        meta.update(training_points=len(y), training_start=str(y.index.min()), training_end=str(y.index.max()), features=list(X.columns))
    pred = np.asarray(pred, float)
    if pred.shape != (960,) or not np.isfinite(pred).all():
        raise ValueError("模型没有生成960个有限预测值")
    meta["negative_before_clip"] = int((pred < 0).sum())
    meta["seconds"] = time.perf_counter() - tic
    return pd.Series(np.maximum(pred, 0), index=idx, name="predicted_load_kw"), meta


def predict_baseline(name, data, origin, parameters=None, seed=42, threads=4):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=threads):
        return _predict_baseline(name, data, origin, parameters, seed, threads)
