"""Shared, origin-anchored inputs; no future target values in predictors."""
from collections import OrderedDict

import numpy as np
import pandas as pd

from src.validation_protocol import assert_history_before


def target_index(origin):
    return pd.date_range(pd.Timestamp(origin), periods=960, freq="15min", name="timestamp")


class BaselineData:
    def __init__(self, frame, training):
        self.frame = frame.sort_index().copy()
        self.training = dict(training)
        if not self.frame.index.is_unique or not self.frame.index.equals(pd.date_range(self.frame.index.min(), self.frame.index.max(), freq="15min")):
            raise ValueError("baseline要求完整、唯一的15分钟网格")
        self._cache = OrderedDict()

    def history(self, origin):
        h = self.frame.loc[self.frame.index < pd.Timestamp(origin), "load_kw"].copy()
        if h.empty or h.notna().sum() == 0:
            raise ValueError("起点前没有有效历史负荷")
        assert_history_before(h.index, origin)
        # Only the sample's own past is used. Targets are never filled.
        return h.ffill().fillna(h.median())

    def week_references(self, origin, weeks=1):
        origin = pd.Timestamp(origin)
        idx = target_index(origin)
        h = self.history(origin)
        days = ((idx.normalize() - origin).days // 7 + 1) * 7
        references = []
        for offset in range(weeks):
            ref = idx - pd.to_timedelta(days + 7 * offset, unit="D")
            assert_history_before(ref, origin)
            references.append(h.reindex(ref).to_numpy())
        values = np.asarray(references)
        if not np.isfinite(values).all():
            raise ValueError("周期参照超出可用历史，请增加预热长度")
        return values

    def covariates(self, idx):
        """Calendar and supplied future exogenous inputs; never reads load_kw."""
        raw = self.frame.reindex(idx)
        if raw[["tmax_c", "tmin_c", "weather"]].isna().any().any():
            raise ValueError("目标日期天气缺失")
        X = pd.DataFrame(index=idx)
        slot = idx.hour * 4 + idx.minute // 15
        for name, value, period in [("slot", slot, 96), ("week", idx.dayofweek, 7), ("year", idx.dayofyear, 365.25)]:
            X[name + "_sin"] = np.sin(2 * np.pi * value / period)
            X[name + "_cos"] = np.cos(2 * np.pi * value / period)
        X["slot"] = slot
        X["weekday"] = idx.dayofweek
        X["month"] = idx.month
        X["tmax"] = raw.tmax_c.to_numpy()
        X["tmin"] = raw.tmin_c.to_numpy()
        X["temp_range"] = X.tmax - X.tmin
        for key, word in [("rain", "雨"), ("sun", "晴"), ("cloud", "云")]:
            X[key] = raw.weather.str.contains(word).astype(int).to_numpy()
        for key, state in [("order_half", "半开"), ("order_full", "全开"), ("order_open", "开")]:
            X[key] = raw.state.eq(state).astype(int).to_numpy()
        X["has_order"] = raw.has_order_record.astype(int).to_numpy()
        return X

    def features(self, origin):
        origin = pd.Timestamp(origin)
        idx = target_index(origin)
        h = self.history(origin)
        X = self.covariates(idx)
        slot = idx.hour * 4 + idx.minute // 15
        last = h.loc[h.index >= origin - pd.Timedelta(days=7)]
        by_slot = last.groupby(last.index.hour * 4 + last.index.minute // 15).mean()
        X["horizon_day"] = (idx.normalize() - origin).days + 1
        X["week_ref"] = self.week_references(origin)[0]
        X["recent_slot_mean"] = pd.Series(slot).map(by_slot).to_numpy()
        X["last_day_slot"] = h.reindex(origin - pd.Timedelta(days=1) + pd.to_timedelta(slot * 15, unit="min")).to_numpy()
        X["recent_mean"] = last.mean()
        X["recent_std"] = last.std()
        X["trend_ratio"] = last.mean() / max(h.tail(96 * 28).mean(), 1)
        raw_recent = self.frame.loc[(self.frame.index < origin) & (self.frame.index >= origin - pd.Timedelta(days=7)), "load_kw"]
        X["recent_missing_rate"] = raw_recent.isna().mean()
        if not np.isfinite(X.to_numpy()).all():
            raise ValueError("历史特征不完整；请检查预热及样本起点")
        return X

    def training_data(self, cutoff):
        cutoff = pd.Timestamp(cutoff)
        if cutoff in self._cache:
            self._cache.move_to_end(cutoff)
            return self._cache[cutoff]
        cfg = self.training
        first = self.frame.index.min().normalize() + pd.Timedelta(days=cfg["warmup_days"])
        origins = pd.date_range(first, cutoff - pd.Timedelta(days=1), freq=f'{cfg["origin_stride_days"]}D')
        origins = origins[origins >= cutoff - pd.Timedelta(days=cfg["history_days"])]
        xs, ys = [], []
        for origin in origins:
            X = self.features(origin)
            keep = X.index < cutoff
            X = X.loc[keep]
            y = self.frame.load_kw.reindex(X.index)
            ok = y.notna()
            xs.append(X.loc[ok])
            ys.append(y.loc[ok])
        if not xs:
            raise ValueError("没有可训练窗口")
        X, y = pd.concat(xs), pd.concat(ys)
        if len(y) < 100 or (y < 0).any():
            raise ValueError("训练样本不足或出现负标签")
        assert_history_before(y.index, cutoff)
        result = X, y
        self._cache[cutoff] = result
        while len(self._cache) > 3:
            self._cache.popitem(last=False)
        return result
