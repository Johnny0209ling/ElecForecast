"""CPU-only fixed-budget models with streaming optimization histories."""
import random
import time
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .features import target_index
from .models import predict_baseline, sequence_covariates


def independent_columns(matrix):
    from scipy.linalg import qr
    _, R, pivots = qr(matrix, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(R))
    tolerance = np.finfo(float).eps * max(matrix.shape) * (diagonal.max() if len(diagonal) else 0)
    rank = int((diagonal > tolerance).sum())
    return sorted(pivots[:rank].tolist())


def train_sarimax(data, origin, params, log):
    from sklearn.preprocessing import StandardScaler
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    frame = data.frame.loc[(data.frame.index < origin) & (data.frame.index >= origin-pd.Timedelta(days=data.training["history_days"]))]
    idx = target_index(origin)
    X, V = sequence_covariates(data, frame.index), sequence_covariates(data, idx)
    varied = X.std().gt(1e-8)
    scaler = StandardScaler().fit(X.loc[:, varied])
    Xn, Vn = scaler.transform(X.loc[:, varied]), scaler.transform(V.loc[:, varied])
    columns = independent_columns(Xn)  # Resolve exact covariate collinearity using training X only.
    Xn, Vn = Xn[:, columns], Vn[:, columns]
    y = frame.load_kw.to_numpy()
    center, scale = float(np.nanmean(y)), max(float(np.nanstd(y)), 1)
    model = SARIMAX((y-center)/scale, exog=Xn, order=(params["ar_order"], 0, 0), seasonal_order=(0, 0, 0, 0),
                    trend="c", enforce_stationarity=True, enforce_invertibility=True)
    counter = [0]
    def callback(unconstrained_parameters):
        counter[0] += 1
        objective = -float(model.loglike(unconstrained_parameters, transformed=False)) / len(y)
        log.record(counter[0], objective=objective)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = model.fit(disp=False, maxiter=params["maxiter"], callback=callback, cov_type="none")
    converged = bool(fit.mle_retvals.get("converged", False))
    log.message(f"SARIMAX optimizer={fit.mle_retvals}; warnings={[str(w.message) for w in caught]}")
    if not converged: raise RuntimeError("SARIMAX未收敛，保留优化日志但不视为有效对照成绩")
    result = np.asarray(fit.forecast(960, exog=Vn))*scale + center
    return result, {"training_points": int(np.isfinite(y).sum()), "training_start": str(frame.index.min()),
                    "training_end": str(frame.index.max()), "actual_iterations": counter[0], "converged": converged,
                    "independent_covariates": X.loc[:, varied].columns[columns].tolist(),
                    "rank_policy": "training-only pivoted QR; no target-based feature selection",
                    "warnings": [str(w.message) for w in caught], "loss_kind": "negative_loglik_standardized_target"}


def _train(name, data, origin, params, seed, threads, log):
    random.seed(seed)
    np.random.seed(seed)
    tic = time.perf_counter()
    origin = pd.Timestamp(origin)
    log.message(f"START {name} origin={origin} seed={seed} threads={threads} device=cpu parameters={params}")
    meta = {"model_id": name, "parameters": params, "seed": seed, "threads": threads, "device": "cpu"}
    if name in ["seasonal_day", "seasonal_week", "multiweek_mean", "ridge"]:
        pred, details = predict_baseline(name, data, origin, params, seed, threads)
        meta.update(details, loss_kind="not_applicable_no_iterative_training")
        log.message("No epoch/iteration loss curve: rule or closed-form Ridge; final forecast metrics recorded separately.")
        return pred, meta
    if name == "sarimax_fourier":
        raw, details = train_sarimax(data, origin, params, log)
        meta.update(details)
    else:
        X, y = data.training_data(origin)
        V = data.features(origin)
        actual = data.frame.load_kw.reindex(V.index)
        ok = actual.notna()
        if not ok.any(): raise ValueError("仅允许开发窗口记录评价曲线，不读取最终空标签")
        rounds = params.get("n_estimators", params.get("iterations"))
        if name == "lightgbm":
            from lightgbm import LGBMRegressor
            def callback(env):
                metrics = {item[0]: item[2] for item in env.evaluation_result_list if item[1] == "rmse"}
                log.record(env.iteration+1, metrics["train"], metrics["development"])
            model = LGBMRegressor(**params, random_state=seed, data_random_seed=seed, feature_fraction_seed=seed,
                bagging_seed=seed, n_jobs=threads, device_type="cpu", verbosity=-1, deterministic=True,
                force_col_wise=True, metric="rmse")
            model.fit(X, y, eval_X=(X, V.loc[ok]), eval_y=(y, actual.loc[ok]), eval_names=["train", "development"], callbacks=[callback])
            actual_rounds = model.booster_.current_iteration()
        elif name == "xgboost":
            import xgboost as xgb
            class Recorder(xgb.callback.TrainingCallback):
                def after_iteration(self, model, epoch, evals_log):
                    log.record(epoch+1, float(evals_log["validation_0"]["rmse"][-1]), float(evals_log["validation_1"]["rmse"][-1]))
                    return False
            model = xgb.XGBRegressor(**params, random_state=seed, n_jobs=threads, device="cpu", tree_method="hist",
                                    objective="reg:squarederror", eval_metric="rmse", callbacks=[Recorder()])
            model.fit(X, y, eval_set=[(X, y), (V.loc[ok], actual.loc[ok])], verbose=False)
            actual_rounds = model.get_booster().num_boosted_rounds()
        elif name == "catboost":
            from catboost import CatBoostRegressor
            class Recorder:
                def after_iteration(self, info):
                    log.record(info.iteration, float(info.metrics["learn"]["RMSE"][-1]), float(info.metrics["validation"]["RMSE"][-1]))
                    return True
            model = CatBoostRegressor(**params, random_seed=seed, thread_count=threads, task_type="CPU", loss_function="RMSE",
                                      eval_metric="RMSE", use_best_model=False, allow_writing_files=False, verbose=False)
            model.fit(X, y, eval_set=(V.loc[ok], actual.loc[ok]), callbacks=[Recorder()], use_best_model=False, verbose=False)
            actual_rounds = model.tree_count_
        else:
            raise ValueError(name)
        if actual_rounds != rounds:
            raise RuntimeError(f"实际轮数{actual_rounds}与固定预算{rounds}不一致，不静默采用其他轮次")
        raw = np.asarray(model.predict(V), float)
        meta.update(training_points=len(y), training_start=str(y.index.min()), training_end=str(y.index.max()),
                    features=list(X.columns), actual_iterations=int(actual_rounds), loss_kind="raw_output_rmse_kw",
                    development_labels_used_for="evaluation_only_no_early_stop_or_best_iteration")
    raw = np.asarray(raw, float)
    if raw.shape != (960,) or not np.isfinite(raw).all(): raise ValueError("没有生成完整960点有限预测")
    meta.update(negative_before_clip=int((raw<0).sum()), seconds=time.perf_counter()-tic)
    return pd.Series(np.maximum(raw, 0), index=target_index(origin), name="predicted_load_kw"), meta


def train_logged(name, data, origin, params, seed, threads, log):
    with threadpool_limits(limits=threads):
        return _train(name, data, origin, params, seed, threads, log)
