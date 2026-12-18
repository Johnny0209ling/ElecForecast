"""Time leakage, exact event gating, missing supervision and CPU reproducibility."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from baselines.deep.data import DeepData
from baselines.deep.models import build_model,loss_terms
from baselines.deep.train import fit,load_checkpoint,predict,select_epoch,set_seed


class DeepBackboneTests(unittest.TestCase):
    def frame(self):
        idx=pd.date_range("2020-01-01",periods=120*96,freq="15min",name="timestamp")
        slot=idx.hour*4+idx.minute//15
        frame=pd.DataFrame({"load_kw":1000+100*np.sin(2*np.pi*slot/96),
                 "tmax_c":25+np.sin(idx.dayofyear/20),"tmin_c":15.,"weather":"晴",
                 "state":None,"has_order_record":False},index=idx)
        frame.loc["2020-03-15 10:00","load_kw"]=np.nan
        frame.loc["2020-03-20 01:00",["load_kw","state","has_order_record"]]=[0.,"全开",True]
        return frame

    def cfg(self):
        cfg=json.loads(Path("baselines/deep/config_pilot.json").read_text(encoding="utf-8"))
        cfg["threads"]=1
        cfg["training"].update(history_days=20,context_days=2)
        cfg["architecture"].update(width=8,projection_dim=2,decoder_dim=2,temporal_hidden=8,event_hidden=8)
        cfg["optimizer"].update(max_epochs=3,patience_epochs=3,batch_size=8)
        return cfg

    def test_future_load_and_future_missingness_cannot_change_training_or_inputs(self):
        frame=self.frame();cfg=self.cfg();cutoff=pd.Timestamp("2020-04-01")
        changed=frame.copy();changed.loc[changed.index>=cutoff,"load_kw"]=np.nan
        a,b=DeepData(frame,cfg["training"]),DeepData(changed,cfg["training"])
        da,db=a.dataset(cutoff),b.dataset(cutoff)
        self.assertEqual(da.transform.save_dict(),db.transform.save_dict())
        for sa,sb in zip(da.tensors,db.tensors):
            for va,vb in zip(sa,sb):torch.testing.assert_close(va,vb,rtol=0,atol=0)
        for va,vb in zip(a.inputs(cutoff,da.transform),b.inputs(cutoff,db.transform)):
            np.testing.assert_array_equal(va,vb)

    def test_partial_windows_keep_latest_labels_and_mask_missing_without_imputing(self):
        cfg=self.cfg();data=DeepData(self.frame(),cfg["training"]);ds=data.dataset("2020-04-01")
        self.assertEqual(int(ds[-1][5].sum()),96)
        self.assertEqual(ds.metadata["training_end"],"2020-03-31 23:45:00")
        observed=data.frame.loc[(data.frame.index>=pd.Timestamp("2020-03-12")) & (data.frame.index<pd.Timestamp("2020-04-01")),"load_kw"].notna().sum()
        self.assertAlmostEqual(sum(float(x[6].sum()) for x in ds),observed,places=2)
        for origin,pos,mask,complete in ds.samples:
            raw=data.raw[pos:pos+960]
            self.assertFalse(np.any(mask & ~np.isfinite(raw)))
        self.assertTrue(any(((sample[4]*ds.transform.target_scale+ds.transform.target_mean).abs()<1e-3)[sample[5].bool()].any() for sample in ds))

    def test_constant_training_covariates_have_unit_scale_not_tiny_scale(self):
        cfg=self.cfg();data=DeepData(self.frame(),cfg["training"]);tr=data.transform("2020-04-01")
        index=data.cov.columns.get_loc("order_open")
        self.assertEqual(tr.cov_scale[index],1.)

    def test_shared_initial_backbone_and_exact_point_event_gate(self):
        cfg=self.cfg();data=DeepData(self.frame(),cfg["training"])
        set_seed(42,1);standard=build_model("tide_small",data.context,len(data.columns),cfg["architecture"]).eval()
        set_seed(42,1);candidate=build_model("tide_event_extrema",data.context,len(data.columns),cfg["architecture"]).eval()
        for key,value in standard.state_dict().items():torch.testing.assert_close(value,candidate.backbone.state_dict()[key],rtol=0,atol=0)
        args=[torch.from_numpy(a).unsqueeze(0) for a in data.inputs("2020-04-01",data.transform("2020-04-01"))]
        args[-1]=torch.zeros_like(args[-1]);args[-1][:,3,0]=1
        with torch.no_grad():
            torch.testing.assert_close(standard(*args),candidate(*args),rtol=0,atol=0)
            candidate.event_adapter[-1].bias.fill_(.5)
            out,base,adjustment=candidate.forward_parts(*args)
        self.assertEqual(int(torch.count_nonzero(adjustment)),1)
        self.assertAlmostEqual(float(adjustment[0,3]),.5)
        torch.testing.assert_close(out-base,adjustment,rtol=1e-5,atol=1e-6)

    def test_future_covariates_have_an_actual_forward_path(self):
        cfg=self.cfg();data=DeepData(self.frame(),cfg["training"]);set_seed(42,1)
        model=build_model("tide_small",data.context,len(data.columns),cfg["architecture"]).eval()
        args=[torch.from_numpy(a).unsqueeze(0) for a in data.inputs("2020-04-01",data.transform("2020-04-01"))]
        with torch.no_grad():
            first=model(*args);args[2][:,:,9]+=1;second=model(*args)
        self.assertGreater(float((first-second).abs().max()),1e-5)

    def test_incomplete_days_are_excluded_from_extrema_loss(self):
        pred=torch.ones(1,960,requires_grad=True);target=torch.zeros(1,960);mask=torch.zeros(1,960);mask[0,0]=1
        weights=mask.clone();days=torch.zeros(1,10)
        point,maximum,minimum=loss_terms(pred,target,mask,weights,days)
        self.assertEqual(float(point.detach()),1.)
        self.assertEqual(float(maximum.detach()),0.)
        self.assertEqual(float(minimum.detach()),0.)
        (point+maximum+minimum).backward();self.assertTrue(torch.isfinite(pred.grad).all())

    def test_epoch_selection_uses_two_inner_curves_and_common_prefix(self):
        a=[{"validation_RMSE_kw":v} for v in [10,7,8,1]]
        b=[{"validation_RMSE_kw":v} for v in [8,7,6]]
        selected,info=select_epoch([a,b])
        self.assertEqual(selected,2)  # tie at mean=7: earliest epoch wins
        self.assertEqual(info["common_epochs"],3)

    def test_repeatable_training_checkpoint_reload_and_valid_predictions(self):
        cfg=self.cfg();data=DeepData(self.frame(),cfg["training"])
        with tempfile.TemporaryDirectory() as temp:
            outputs=[]
            for repeat in range(2):
                rows,meta,trained=fit("tide_small",data,"2020-04-01",cfg,Path(temp)/str(repeat),"test",fixed_epochs=3)
                model,tr=trained.model,trained.transform
                pred,_=predict(model,data,"2020-04-01",tr);outputs.append(pred)
                self.assertEqual(len(rows),3);self.assertTrue(np.isfinite(pred).all());self.assertTrue((pred>=0).all())
                self.assertLess(rows[-1]["train_point_MSE"],rows[0]["train_point_MSE"])
                self.assertFalse(meta["outer_labels_used_during_training"])
                self.assertIsNone(trained.checkpoint)
                self.assertFalse(meta["weights_saved"])
                self.assertFalse(list((Path(temp)/str(repeat)).glob("*.pt")))
            np.testing.assert_array_equal(outputs[0],outputs[1])

    def test_default_config_is_fixed_300_without_early_stopping(self):
        cfg=json.loads(Path("baselines/deep/config_fixed_300.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["optimizer"]["max_epochs"],300)
        self.assertFalse(cfg["optimizer"]["early_stopping"])
        self.assertEqual(cfg["epoch_selection"],"fixed_epochs_no_search")
        self.assertEqual(cfg["save_weights_for_models"],["tide_event_extrema"])

    def test_outer_evaluation_does_not_select_epochs_or_change_weights(self):
        cfg=self.cfg();cfg["optimizer"].update(early_stopping=False,patience_epochs=0)
        with tempfile.TemporaryDirectory() as temp:
            saved=[];metrics=[]
            for changed in [False,True]:
                frame=self.frame()
                if changed:frame.loc[frame.index>=pd.Timestamp("2020-04-01"),"load_kw"]+=10000
                data=DeepData(frame,cfg["training"])
                rows,meta,trained=fit("tide_event_extrema",data,"2020-04-01",cfg,Path(temp)/str(changed),"test",
                                   fixed_epochs=4,evaluation_origin="2020-04-01")
                restored,tr,payload=load_checkpoint(trained.checkpoint);saved.append(payload["state_dict"]);metrics.append(rows[-1]["outer_RMSE_kw"])
                memory_pred,_=predict(trained.model,data,"2020-04-01",trained.transform)
                saved_pred,_=predict(restored,data,"2020-04-01",tr)
                np.testing.assert_array_equal(memory_pred,saved_pred)
                self.assertTrue(meta["weights_saved"])
                self.assertEqual(len(rows),4)
                self.assertEqual(payload["epochs"],4)
                self.assertIn("optimizer_state_dict",payload)
                self.assertFalse(meta["early_stopping"])
                self.assertTrue(meta["outer_labels_evaluated_each_epoch"])
                self.assertTrue(all(r["outer_RMSE_kw"] is not None for r in rows))
                self.assertFalse(meta["outer_labels_used_for_gradient_or_epoch_selection"])
            for key in saved[0]:torch.testing.assert_close(saved[0][key],saved[1][key],rtol=0,atol=0)
            self.assertNotEqual(metrics[0],metrics[1])


if __name__=="__main__":unittest.main()
