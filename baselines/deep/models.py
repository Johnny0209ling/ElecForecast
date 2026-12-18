"""TiDE architecture reference implementation and separately gated event adapter.

Reference: https://arxiv.org/html/2304.08424v5 section 4.
Project implementation, not author-supplied weights or a certified library clone.
"""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, n_in, hidden, n_out, dropout, normalize=True):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(n_in,hidden),nn.ReLU(),nn.Linear(hidden,n_out),nn.Dropout(dropout))
        self.skip = nn.Linear(n_in,n_out)
        # Normalizing a scalar output would erase its signal.
        self.norm = nn.LayerNorm(n_out) if normalize and n_out>1 else nn.Identity()

    def forward(self,x):
        return self.norm(self.hidden(x)+self.skip(x))


class SmallTiDE(nn.Module):
    def __init__(self, context, n_covariates, config):
        super().__init__()
        self.context, self.horizon, self.config = context,960,dict(config)
        w,p,d = config["width"],config["projection_dim"],config["decoder_dim"]
        drop = config["dropout"]
        self.projection = ResidualBlock(n_covariates,w,p,drop)
        enc = [ResidualBlock(context+(context+960)*p,w,w,drop)]
        enc += [ResidualBlock(w,w,w,drop) for _ in range(config["encoder_layers"]-1)]
        self.encoder = nn.Sequential(*enc)
        dec = [ResidualBlock(w,w,w,drop) for _ in range(config["decoder_layers"]-1)]
        dec += [ResidualBlock(w,w,960*d,drop)]
        self.decoder = nn.Sequential(*dec)
        self.raw_covariate_skip=bool(config.get("raw_covariate_skip",False))
        self.temporal = ResidualBlock(d+p+(n_covariates if self.raw_covariate_skip else 0),config["temporal_hidden"],1,drop,normalize=False)
        rank=int(config.get("linear_residual_rank",0))
        self.linear_residual = nn.Sequential(nn.Linear(context,rank,bias=False),nn.Linear(rank,960)) if rank else nn.Linear(context,960)
        self.reference_index=config.get("reference_index")
        self.reference_residual_bound=config.get("reference_residual_bound")
        if self.reference_residual_bound is not None:
            if self.reference_index is None or float(self.reference_residual_bound)<=0:
                raise ValueError("A positive residual bound requires an output reference")
        if self.reference_index is not None:
            if not 0<=self.reference_index<n_covariates:raise ValueError("Invalid known-history reference channel")
            # Adapted versions start from the legal weekly reference exactly.
            # These are explicit project adaptations, not the unmodified TiDE.
            last=self.linear_residual[-1] if rank else self.linear_residual
            nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
            for layer in [self.temporal.hidden[2],self.temporal.skip]:
                nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward_parts(self,history,historical_covariates,future_covariates):
        projected = self.projection(torch.cat([historical_covariates,future_covariates],dim=1))
        encoded = self.encoder(torch.cat([history,projected.flatten(1)],dim=1))
        decoded = self.decoder(encoded).reshape(-1,960,self.config["decoder_dim"])
        future = projected[:,self.context:]
        temporal=[decoded,future]
        if self.raw_covariate_skip:temporal.append(future_covariates)
        base = self.temporal(torch.cat(temporal,dim=-1)).squeeze(-1)+self.linear_residual(history)
        if self.reference_residual_bound is not None:
            limit=float(self.reference_residual_bound)
            base=limit*torch.tanh(base/limit)
        if self.reference_index is not None:base=base+future_covariates[:,:,self.reference_index]
        return base,encoded,decoded,future

    def forward(self,history,historical_covariates,future_covariates,events):
        return self.forward_parts(history,historical_covariates,future_covariates)[0]


class EventExtremaTiDE(nn.Module):
    def __init__(self,context,n_covariates,config):
        super().__init__()
        self.backbone = SmallTiDE(context,n_covariates,config)
        self.event_context = nn.Linear(config["width"],8)
        n_in = 8+config["decoder_dim"]+config["projection_dim"]+3+1
        self.event_adapter = nn.Sequential(nn.Linear(n_in,config["event_hidden"]),nn.ReLU(),nn.Linear(config["event_hidden"],1))
        # Begin with exactly the same backbone prediction; no fixed state effect.
        nn.init.zeros_(self.event_adapter[-1].weight)
        nn.init.zeros_(self.event_adapter[-1].bias)
        self.register_buffer("horizon_position",torch.linspace(0,1,960).reshape(1,960,1))

    def forward_parts(self,history,historical_covariates,future_covariates,events):
        base,encoded,decoded,projected = self.backbone.forward_parts(history,historical_covariates,future_covariates)
        context = self.event_context(encoded).unsqueeze(1).expand(-1,960,-1)
        position = self.horizon_position.expand(history.shape[0],-1,-1)
        raw = self.event_adapter(torch.cat([context,decoded,projected,events,position],dim=-1)).squeeze(-1)
        adjustment = events.sum(dim=-1).clamp(0,1)*raw
        return base+adjustment,base,adjustment

    def forward(self,history,historical_covariates,future_covariates,events):
        return self.forward_parts(history,historical_covariates,future_covariates,events)[0]


def build_model(name, context, n_covariates, architecture):
    family=architecture.get("model_family",name)
    if family=="tide_small":
        return SmallTiDE(context,n_covariates,architecture)
    if family=="tide_event_extrema":
        return EventExtremaTiDE(context,n_covariates,architecture)
    raise ValueError(name)


def loss_terms(prediction,target,mask,point_weight,day_weight):
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("Nonfinite prediction/target reached loss")
    point = ((prediction-target).square()*point_weight*mask).sum()/point_weight.sum().clamp_min(1e-12)
    pred_days, true_days = prediction.reshape(-1,10,96),target.reshape(-1,10,96)
    complete = mask.reshape(-1,10,96).bool().all(dim=-1)
    weights = day_weight*complete
    maximum = ((pred_days.amax(dim=-1)-true_days.amax(dim=-1)).square()*weights).sum()/weights.sum().clamp_min(1e-12)
    minimum = ((pred_days.amin(dim=-1)-true_days.amin(dim=-1)).square()*weights).sum()/weights.sum().clamp_min(1e-12)
    return point,maximum,minimum
