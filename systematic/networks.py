"""Lightweight sequence controls and a shared point regression model."""
import torch
from torch import nn
from torch.nn import functional as F
from baselines.deep.models import SmallTiDE


class TemporalConv(nn.Module):
    """Causal day-axis convolutions. Each day is a vector of 96 slots."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Conv1d(96, 32, 1)
        self.blocks = nn.ModuleList(nn.Conv1d(32, 32, 2, dilation=d) for d in (1, 2, 4, 8))
        self.readout = nn.Linear(32, 960)

    def forward(self, history):
        x = self.embed(history.reshape(-1, 14, 96).transpose(1, 2))
        for layer in self.blocks:
            x = x + F.relu(layer(F.pad(x, (layer.dilation[0], 0))))
        return self.readout(x[:, :, -1])


class SequenceControl(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.family = spec['family']
        if self.family == 'TCN':
            self.main = TemporalConv()
        elif self.family in ('NLinear', 'DLinear'):
            self.main = nn.Linear(1344, 960)
            if self.family == 'DLinear':
                self.trend = nn.Linear(1344, 960)
        else:
            raise ValueError(self.family)
        self.external = nn.Linear(19, 1, bias=False) if spec.get('exogenous') else None
        if self.external is not None:
            nn.init.zeros_(self.external.weight)

    def forward(self, history, past, future, events):
        if self.family == 'NLinear':
            last = history[:, -1:]
            out = self.main(history - last) + last
        elif self.family == 'DLinear':
            padded = F.pad(history[:, None], (12, 12), mode='replicate')
            trend = F.avg_pool1d(padded, 25, stride=1).squeeze(1)
            out = self.main(history - trend) + self.trend(trend)
        else:
            out = self.main(history)
        if self.external is not None:
            out = out + self.external(future[:, :, :19]).squeeze(-1)
        return out


def network(spec, arch):
    if spec['family'] == 'TiDE':
        options = dict(arch, projection_dim=spec['projection'], raw_covariate_skip=spec.get('skip', False))
        net = SmallTiDE(1344, 20, options)
        if not spec['norm']:
            net.projection.norm = nn.Identity()
        return net
    if spec['family'] == 'MLP':
        return nn.Sequential(nn.Linear(spec['features'], 64), nn.ReLU(),
                             nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    return SequenceControl(spec)
