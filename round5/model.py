"""Variable-context holiday TiDE with optional daily load profiles."""
import torch
from torch import nn

from baselines.deep.models import EventExtremaTiDE
from holiday_experiment.features import HolidayProjection


def build_tide(architecture, context_days, scales, adapter=None, event_branch=True,
               holiday_features=True):
    """Keep the plain backbone common to the independent feature controls."""
    if event_branch and holiday_features:
        return CalendarTiDE(architecture, context_days, scales, adapter)
    if context_days != 14 or scales or adapter is not None:
        raise ValueError('Ablation controls require the 14-day unmodified backbone')
    from round4.fit import make_tide
    model = make_tide(architecture, {'event': event_branch})
    if holiday_features:
        model.projection = HolidayProjection(model.projection)
    return model


def weighted_loss(err, weight, spec):
    """Errors are standardized. Zero weights exclude unavailable labels."""
    objective = spec.get('objective', 'mse')
    if objective == 'mixed':
        alpha = spec['mae_weight']
        values = (1 - alpha) * err.square() + alpha * err.abs()
    elif objective == 'huber':
        values = nn.functional.huber_loss(err, torch.zeros_like(err),
                                          reduction='none', delta=spec['delta'])
    elif objective == 'mse':
        values = err.square()
    else:
        raise ValueError(objective)
    return (values * weight).sum() / weight.sum()


class DailyGate(nn.Module):
    """Condition four covariate groups on the known features of each day."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(23, 8), nn.Tanh(), nn.Linear(8, 4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        # calendar, weather, orders, missing (fixed), holiday
        self.register_buffer('group', torch.tensor([0]*9 + [1]*6 + [2]*4 + [4] + [3]*3))

    def forward(self, features):
        daily = features.reshape(len(features), -1, 96, 23)
        gates = 2 * self.net(daily.mean(2)).sigmoid()
        scale = torch.cat([gates, torch.ones_like(gates[..., :1])], -1)
        return (daily * scale.index_select(-1, self.group).unsqueeze(2)).flatten(1, 2)


class CalendarTiDE(EventExtremaTiDE):
    def __init__(self, architecture, context_days, scales, adapter=None):
        if any(days <= 0 or days > context_days for days in scales):
            raise ValueError("Profile exceeds the observed context")
        super().__init__(context_days * 96, 20, architecture)
        self.backbone.projection.norm = nn.Identity()
        self.backbone.projection = HolidayProjection(self.backbone.projection)
        self.scales = scales
        self.adapter = adapter
        if adapter == 'feature_gate':
            self.gate = DailyGate()
        elif adapter == 'holiday_residual':
            self.holiday = nn.Sequential(nn.Linear(24, 8), nn.SiLU(), nn.Linear(8, 1))
            nn.init.zeros_(self.holiday[-1].weight)
            nn.init.zeros_(self.holiday[-1].bias)
        elif adapter is not None:
            raise ValueError(adapter)
        if scales:
            # A4 starts at exactly A1's prediction and learns one correction per lead day.
            self.adjust = nn.Linear(len(scales), 10, bias=False)
            nn.init.zeros_(self.adjust.weight)

    def forward(self, history, past, future, events):
        if self.adapter == 'feature_gate':
            past, future = self.gate(past), self.gate(future)
        prediction = super().forward(history, past, future, events)
        if self.adapter == 'holiday_residual':
            # Use only the published calendar flag, never the observed future load.
            inputs = torch.cat([future, prediction.detach().unsqueeze(-1)], -1)
            prediction = prediction + future[..., -3] * self.holiday(inputs).squeeze(-1)
        if self.scales:
            days = history.reshape(len(history), -1, 96)
            profiles = torch.stack([days[:, -s:].mean(1) for s in self.scales], dim=-1)
            correction = self.adjust(profiles).transpose(1, 2).flatten(1)
            prediction = prediction + correction
        return prediction
