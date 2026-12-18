"""Cutoff-fitted transforms and origin-local histories; unknown labels stay masked."""
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from baselines.features import BaselineData


@dataclass
class Transform:
    cutoff: str
    target_mean: float
    target_scale: float
    cov_mean: list
    cov_scale: list
    covariate_columns: list
    reference_features: bool = False

    def save_dict(self):
        return asdict(self)


class DeepData:
    def __init__(self, frame, training):
        self.frame = frame.sort_index().copy()
        self.training = dict(training)
        self.shared = BaselineData(self.frame, training)
        self.cov = self.shared.covariates(self.frame.index)
        self.columns = self.cov.columns.tolist() + ["historical_load_missing"]
        if training.get("reference_features",False):
            self.columns += ["weekly_reference_z","recent_slot_mean_z","recent_level_z"]
        self.raw = self.frame.load_kw.to_numpy(dtype=float)
        if np.isinf(self.raw).any() or np.any(self.raw[np.isfinite(self.raw)] < 0):
            raise ValueError("Unresolved nonfinite/negative raw target")
        self.filled = self.frame.load_kw.ffill().to_numpy(dtype=float)
        self.events = self.cov[["order_half", "order_full", "order_open"]].to_numpy(dtype=np.float32)
        self.context = training["context_days"] * 96

    def position(self, origin):
        return int(self.frame.index.get_loc(pd.Timestamp(origin)))

    def transform(self, cutoff):
        cutoff = pd.Timestamp(cutoff)
        keep = (self.frame.index < cutoff) & (self.frame.index >= cutoff-pd.Timedelta(days=self.training["history_days"]))
        y = self.raw[keep]
        if np.isfinite(y).sum() < 100:
            raise ValueError("Insufficient training labels")
        cov = self.cov.loc[keep]
        scales=cov.std(ddof=0)
        scales=scales.where(scales>1e-6,1.)
        return Transform(str(cutoff), float(np.nanmean(y)), max(float(np.nanstd(y)),1.),
                         cov.mean().to_numpy().tolist(), scales.to_numpy().tolist(), self.columns,
                         bool(self.training.get("reference_features",False)))

    def inputs(self, origin, transform):
        pos = self.position(origin)
        if pos < self.context or pos + 960 > len(self.frame):
            raise ValueError("History or supplied future covariates outside audited grid")
        history = self.filled[pos-self.context:pos].copy()
        if not np.isfinite(history).all():
            history = np.where(np.isfinite(history), history, np.nanmedian(self.raw[:pos]))
        cov = self.cov.iloc[pos-self.context:pos+960].to_numpy(dtype=float)
        cov = (cov - np.asarray(transform.cov_mean)) / np.asarray(transform.cov_scale)
        # This channel describes history only, never future target availability.
        missing = np.r_[~np.isfinite(self.raw[pos-self.context:pos]), np.zeros(960,dtype=bool)]
        cov = np.column_stack([cov,missing])
        if transform.reference_features:
            # Every reference is anchored before this sample's own origin,
            # including forecast days 8--10; historical event lows are not edited.
            weekly=np.median(self.shared.week_references(origin,weeks=4),axis=0)
            recent=self.shared.history(origin).tail(7*96)
            means=recent.groupby(recent.index.hour*4+recent.index.minute//15).mean()
            future_index=self.frame.index[pos:pos+960]
            slots=future_index.hour*4+future_index.minute//15
            extra=np.column_stack([weekly,means.reindex(slots).to_numpy(),np.full(960,recent.mean())])
            extra=(extra-transform.target_mean)/transform.target_scale
            cov=np.column_stack([cov,np.vstack([np.zeros((self.context,3)),extra])])
        values = [(history-transform.target_mean)/transform.target_scale, cov[:self.context], cov[self.context:], self.events[pos:pos+960]]
        if any(not np.isfinite(a).all() for a in values):
            raise ValueError("Nonfinite input after history-only imputation")
        return tuple(np.asarray(a,dtype=np.float32) for a in values)

    def dataset(self, cutoff):
        return WindowDataset(self, cutoff, self.transform(cutoff))


class WindowDataset(Dataset):
    def __init__(self, data, cutoff, transform):
        self.data, self.transform = data, transform
        self.cutoff = pd.Timestamp(cutoff)
        first = data.frame.index.min().normalize() + pd.Timedelta(days=max(data.training["warmup_days"],data.training["context_days"]))
        first = max(first, self.cutoff-pd.Timedelta(days=data.training["history_days"]))
        self.origins = pd.date_range(first, self.cutoff-pd.Timedelta(days=1), freq=f'{data.training["origin_stride_days"]}D')
        self.cutoff_position = data.position(self.cutoff)
        coverage = np.zeros(len(data.frame),dtype=np.float64)
        day_coverage = np.zeros((len(data.frame)+95)//96,dtype=np.float64)
        self.samples = []
        for origin in self.origins:
            pos = data.position(origin)
            ids = np.arange(pos,pos+960)
            mask = (ids < self.cutoff_position) & np.isfinite(data.raw[ids])
            if not mask.any():
                continue
            coverage[ids[mask]] += 1
            complete = mask.reshape(10,96).all(axis=1)
            day_ids = pos//96 + np.arange(10)
            day_coverage[day_ids[complete]] += 1
            self.samples.append((origin,pos,mask,complete))
        self.tensors = []
        for origin,pos,mask,complete in self.samples:
            ids = np.arange(pos,pos+960)
            target = np.zeros(960,dtype=np.float32)
            target[mask] = (data.raw[ids[mask]]-transform.target_mean)/transform.target_scale
            point_weight = np.zeros(960,dtype=np.float32)
            point_weight[mask] = 1/coverage[ids[mask]]
            day_ids = pos//96+np.arange(10)
            day_weight = np.zeros(10,dtype=np.float32)
            day_weight[complete] = 1/day_coverage[day_ids[complete]]
            arrays = (*data.inputs(origin,transform), target,mask.astype(np.float32),point_weight,day_weight)
            self.tensors.append(tuple(torch.from_numpy(a) for a in arrays))
        if not self.tensors:
            raise ValueError("No valid training windows")
        used = np.flatnonzero(coverage)
        self.metadata = {"cutoff":str(self.cutoff),"sample_origins":len(self.tensors),"unique_target_labels":len(used),
                         "training_start":str(data.frame.index[used[0]]),"training_end":str(data.frame.index[used[-1]]),
                         "partial_window_policy":"mask individual unavailable targets; keep latest observed labels",
                         "overlap_weighting":"inverse point/complete-day training multiplicity",
                         "input_covariates":data.columns}

    def __len__(self):
        return len(self.tensors)

    def __getitem__(self,index):
        return self.tensors[index]
