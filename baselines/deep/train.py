"""Deterministic fixed-epoch CPU fitting; evaluation never controls training."""
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines.cpu_logging import write_json
from src.validation_protocol import point_metrics
from .data import Transform
from .models import build_model, loss_terms
from .variants import auxiliary_scale


@dataclass
class FittedState:
    model: torch.nn.Module
    transform: Transform
    checkpoint: Path | None


def set_seed(seed,threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def predict(model,data,origin,transform,clip=True):
    model.eval()
    with torch.no_grad():
        inputs = [torch.from_numpy(a).unsqueeze(0) for a in data.inputs(origin,transform)]
        raw = model(*inputs).squeeze(0).numpy().astype(float)*transform.target_scale+transform.target_mean
    if raw.shape!=(960,) or not np.isfinite(raw).all():
        raise ValueError("Model must emit 960 finite predictions")
    return (np.maximum(raw,0) if clip else raw), int((raw<0).sum())


def load_checkpoint(path):
    value = torch.load(path,map_location="cpu",weights_only=True)
    model = build_model(value["model_id"],value["context"],value["n_covariates"],value["architecture"])
    model.load_state_dict(value["state_dict"])
    model.eval()
    return model,Transform(**value["transform"]),value


def select_epoch(curves):
    length = min(len(c) for c in curves)
    if not length:
        raise ValueError("No common inner epochs")
    values = np.array([[row["validation_RMSE_kw"] for row in c[:length]] for c in curves],dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Invalid inner validation curve")
    means = values.mean(axis=0)
    epoch = int(means.argmin())+1
    return epoch,{"rule":"earliest minimum mean inner RMSE over common logged epochs", "common_epochs":length,
                  "selected_epoch":epoch,"selected_mean_inner_RMSE_kw":float(means[epoch-1]),
                  "individual_logged_epochs":[len(c) for c in curves]}


def plot_loss(rows,path,name,stage):
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    epochs=[r["epoch"] for r in rows]
    axes[0].plot(epochs,[r["train_point_RMSE_kw"] for r in rows],label="Training (overlap weighted)")
    if rows[0]["validation_RMSE_kw"] is not None:
        axes[0].plot(epochs,[r["validation_RMSE_kw"] for r in rows],label="Inner validation")
    if rows[0].get("outer_RMSE_kw") is not None:
        axes[0].plot(epochs,[r["outer_RMSE_kw"] for r in rows],label="Outer evaluation only; no selection")
    axes[0].set(xlabel="Epoch",ylabel="RMSE (kW)",title=f"{name}: {stage}")
    axes[0].legend(fontsize=8)
    for field,label in [("train_total_loss","Total"),("train_point_MSE","Point MSE"),("train_daily_max_MSE","Daily max MSE"),("train_daily_min_MSE","Daily min MSE")]:
        axes[1].plot(epochs,[r[field] for r in rows],label=label,linewidth=.9)
    axes[1].set(xlabel="Epoch",ylabel="Standardized-target loss",title="Same trained model evaluated after each epoch")
    axes[1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(path,dpi=135);plt.close(fig)


def fit(name,data,cutoff,cfg,folder,prefix,validation_origin=None,fixed_epochs=None,progress=None,evaluation_origin=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    set_seed(cfg["seed"],cfg["threads"])
    dataset=data.dataset(cutoff)
    model=build_model(name,data.context,len(data.columns),cfg["architecture"])
    # Extra adapter initialization must not change the backbone's dropout RNG stream.
    set_seed(cfg["seed"],cfg["threads"])
    param_count=sum(p.numel() for p in model.parameters())
    options=cfg["optimizer"]
    if options.get("early_stopping",False):
        raise ValueError("User disabled early stopping; set early_stopping=false")
    specification=cfg["models"][name]
    optimizer=torch.optim.AdamW(model.parameters(),lr=options["learning_rate"],weight_decay=options["weight_decay"])
    schedule=options.get("scheduler","constant")
    if schedule not in ["constant","cosine"]:raise ValueError("Only predeclared constant/cosine learning rates are supported")
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=options.get("schedule_epochs",options["max_epochs"]),
                 eta_min=options.get("minimum_learning_rate",1e-5)) if schedule=="cosine" else None
    loader=DataLoader(dataset,batch_size=options["batch_size"],shuffle=True,num_workers=0,
                      generator=torch.Generator().manual_seed(cfg["seed"]))
    evaluation=DataLoader(dataset,batch_size=options["batch_size"],shuffle=False,num_workers=0)
    save_weights=name in cfg.get("save_weights_for_models",["tide_event_extrema"])
    checkpoint=folder/f"model_{prefix}.pt" if save_weights else None
    text_path=folder/f"fit_{prefix}.log"
    curve_path=folder/f"loss_{prefix}.csv"
    started=time.perf_counter();rows=[];steps=0
    final_weights=(specification["daily_max_weight"],specification["daily_min_weight"])
    epochs=fixed_epochs if fixed_epochs is not None else options["max_epochs"]
    if epochs<1:raise ValueError("Fixed epochs must be positive")
    if validation_origin is not None and evaluation_origin is not None:raise ValueError("Use one evaluation origin")
    observed_origin=evaluation_origin if evaluation_origin is not None else validation_origin
    validation_actual=None
    if observed_origin is not None:
        pos=data.position(observed_origin)
        validation_actual=data.raw[pos:pos+960].copy()
    def save_model(epoch):
        if checkpoint is None:return
        payload={"state_dict":model.state_dict(),"model_id":name,"architecture":cfg["architecture"],
                 "context":data.context,"n_covariates":len(data.columns),"transform":dataset.transform.save_dict(),
                 "epochs":epoch,"seed":cfg["seed"],"model_specification":specification,
                 "optimizer_state_dict":optimizer.state_dict(),"selection_policy":"final_fixed_epoch_no_early_stopping"}
        payload.update(training_config=cfg["training"],optimizer_config=options,
                       lr_scheduler_state_dict=scheduler.state_dict() if scheduler is not None else None)
        temporary=checkpoint.with_suffix(".pt.tmp")
        torch.save(payload,temporary);temporary.replace(checkpoint)
    with text_path.open("a",encoding="utf-8",buffering=1) as log,curve_path.open("w",encoding="utf-8-sig",newline="") as curve:
        log.write(f"START model={name} cutoff={cutoff} validation={validation_origin} fixed_epochs={fixed_epochs} seed={cfg['seed']} CPU_threads={cfg['threads']} parameters={param_count}\n")
        log.write(json.dumps({"data":dataset.metadata,"transform":dataset.transform.save_dict(),"optimizer":options,"model":specification},ensure_ascii=False)+"\n")
        writer=None
        for epoch in range(1,epochs+1):
            factor=auxiliary_scale(epoch,specification)
            weights=(factor*final_weights[0],factor*final_weights[1])
            epoch_lr=float(optimizer.param_groups[0]["lr"])
            model.train()
            for batch in loader:
                history,hcov,fcov,events,target,mask,pw,dw=batch
                optimizer.zero_grad(set_to_none=True)
                point,maximum,minimum=loss_terms(model(history,hcov,fcov,events),target,mask,pw,dw)
                loss=point+weights[0]*maximum+weights[1]*minimum
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),options["gradient_clip"],error_if_nonfinite=True)
                optimizer.step();steps+=1
            model.eval()
            sums=np.zeros(3);denominators=np.zeros(3)
            with torch.no_grad():
                for batch in evaluation:
                    history,hcov,fcov,events,target,mask,pw,dw=batch
                    point,maximum,minimum=loss_terms(model(history,hcov,fcov,events),target,mask,pw,dw)
                    den=np.array([float(pw.sum()),float(dw.sum()),float(dw.sum())])
                    sums+=np.array([float(point),float(maximum),float(minimum)])*den
                    denominators+=den
            terms=sums/np.maximum(denominators,1e-12)
            val_rmse=val_mae=outer_rmse=outer_mae=outer_wape=outer_raw_rmse=None
            if observed_origin is not None:
                raw,_=predict(model,data,observed_origin,dataset.transform,clip=False)
                forecast=np.maximum(raw,0)
                score=point_metrics(validation_actual,forecast)
                if evaluation_origin is not None:
                    outer_rmse,outer_mae,outer_wape=score["RMSE"],score["MAE"],score["WAPE_pct"]
                    ok=np.isfinite(validation_actual)
                    outer_raw_rmse=float(np.sqrt(np.square(raw[ok]-validation_actual[ok]).mean()))
                else:
                    val_rmse,val_mae=score["RMSE"],score["MAE"]
            row={"epoch":epoch,"train_point_RMSE_kw":float(np.sqrt(terms[0])*dataset.transform.target_scale),
                 "learning_rate":epoch_lr,"auxiliary_scale":factor,"daily_max_weight":weights[0],"daily_min_weight":weights[1],
                 "validation_RMSE_kw":val_rmse,"validation_MAE_kw":val_mae,
                 "outer_RMSE_kw":outer_rmse,"outer_raw_RMSE_kw":outer_raw_rmse,"outer_MAE_kw":outer_mae,"outer_WAPE_pct":outer_wape,
                 "train_total_loss":float(terms[0]+weights[0]*terms[1]+weights[1]*terms[2]),
                 "train_point_MSE":float(terms[0]),"train_daily_max_MSE":float(terms[1]),"train_daily_min_MSE":float(terms[2]),
                 "optimizer_steps":steps,"elapsed_seconds":time.perf_counter()-started}
            rows.append(row)
            if writer is None:
                writer=csv.DictWriter(curve,fieldnames=list(row));writer.writeheader()
            writer.writerow(row);curve.flush()
            if scheduler is not None:scheduler.step()
            if progress:
                progress(row)
            if epoch==1 or epoch%10==0 or epoch==epochs:
                log.write(f"epoch={epoch}/{epochs} lr={epoch_lr:.8f} auxiliary_scale={factor:.3f} train_RMSE={row['train_point_RMSE_kw']:.3f} inner_RMSE={val_rmse} outer_RMSE={outer_rmse} total_loss={row['train_total_loss']:.6f} seconds={row['elapsed_seconds']:.1f}\n")
        save_model(len(rows))
        metadata={"model_id":name,"seed":cfg["seed"],"device":"cpu","threads":cfg["threads"],
                  "parameters":param_count,"data":dataset.metadata,"transform":dataset.transform.save_dict(),
                  "epochs":len(rows),"optimizer_steps":steps,"best_inner_epoch":None,"best_inner_RMSE":None,
                  "epoch_selection":"fixed_before_training","early_stopping":False,"checkpoint_epoch":len(rows) if save_weights else None,
                  "weights_saved":save_weights,"model_artifact":checkpoint.name if checkpoint is not None else None,
                  "outer_labels_evaluated_each_epoch":evaluation_origin is not None,
                  "outer_labels_used_for_gradient_or_epoch_selection":False,
                  "outer_labels_used_during_training":False,"seconds":time.perf_counter()-started,
                  "model_specification":specification,"optimizer":options,"architecture":cfg["architecture"],"training_configuration":cfg["training"]}
        log.write("FINISH "+json.dumps(metadata,ensure_ascii=False)+"\n")
    write_json(folder/f"metadata_{prefix}.json",metadata)
    plot_loss(rows,folder/f"loss_{prefix}.png",name,"inner validation" if validation_origin is not None else "outer fixed epochs")
    return rows,metadata,FittedState(model,dataset.transform,checkpoint)
