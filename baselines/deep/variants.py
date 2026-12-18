"""Explicit per-version settings; no data-dependent configuration search."""
from copy import deepcopy


def effective_config(config,name):
    cfg=deepcopy(config)
    spec=cfg["models"][name]
    for target in ["architecture","optimizer","training"]:
        overrides=spec.get(target+"_overrides",{})
        if target=="optimizer" and set(overrides)&{"max_epochs","early_stopping"}:
            raise ValueError("A variant may not override the fixed epoch/no-early-stop policy")
        cfg[target].update(overrides)
    cfg["model_variant"]=name
    family=spec.get("model_family",name)
    cfg["architecture"]["model_family"]=family
    if cfg["training"].get("reference_features",False) and cfg["architecture"].get("reference_output",True):
        cfg["architecture"]["reference_index"]=20
    elif cfg["architecture"].get("reference_index") is not None:
        raise ValueError("Reference decoder requires past-only reference features")
    if spec.get("role")=="baseline" and name in cfg.get("save_weights_for_models",[]):
        raise ValueError("Baseline weights must not be saved")
    return cfg


def auxiliary_scale(epoch,spec):
    warmup=int(spec.get("auxiliary_warmup_epochs",0))
    ramp=int(spec.get("auxiliary_ramp_epochs",0))
    if epoch<=warmup:return 0.
    return min(1.,(epoch-warmup)/ramp) if ramp else 1.
