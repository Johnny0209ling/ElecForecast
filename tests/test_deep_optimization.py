"""Legal periodic references, compact initialization and fixed training schedules."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from baselines.deep.data import DeepData
from baselines.deep.models import build_model
from baselines.deep.train import fit,load_checkpoint,predict,set_seed
from baselines.deep.variants import effective_config,auxiliary_scale
from tests import test_deep_backbone as fixtures


class DeepOptimizationTests(unittest.TestCase):
    def cfg(self):
        cfg=fixtures.DeepBackboneTests.cfg(self)
        spec=deepcopy(cfg["models"]["tide_event_extrema"])
        spec.update(model_family="tide_event_extrema",role="candidate",auxiliary_warmup_epochs=1,auxiliary_ramp_epochs=2,
                    daily_max_weight=.03,daily_min_weight=.03)
        name="tide_event_extrema_compact"
        cfg["models"]={name:spec}
        cfg["save_weights_for_models"]=[name]
        cfg["training"]["reference_features"]=True
        cfg["architecture"].update(model_family="tide_event_extrema",reference_index=20,linear_residual_rank=4,encoder_layers=1,decoder_layers=1)
        cfg["optimizer"].update(early_stopping=False,learning_rate=.0003,scheduler="cosine",schedule_epochs=3,minimum_learning_rate=.00001)
        return cfg

    def test_six_predeclared_variants_keep_epochs_and_save_only_candidates(self):
        cfg=json.loads(Path("baselines/deep/config_optimization_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(len(cfg["models"]),6)
        for name,spec in cfg["models"].items():
            current=effective_config(cfg,name)
            self.assertEqual(current["optimizer"]["max_epochs"],300)
            self.assertFalse(current["optimizer"]["early_stopping"])
            self.assertEqual(name in cfg["save_weights_for_models"],spec["role"]=="candidate")
        changed=deepcopy(cfg)
        changed["models"]["tide_small"]["optimizer_overrides"]={"max_epochs":5}
        with self.assertRaises(ValueError):effective_config(changed,"tide_small")

    def test_periodic_features_ignore_future_targets_and_day8_references_are_legal(self):
        cfg=self.cfg();frame=fixtures.DeepBackboneTests.frame(self);origin=pd.Timestamp("2020-04-01")
        changed=frame.copy();changed.loc[changed.index>=origin,"load_kw"]+=1000000
        a,b=DeepData(frame,cfg["training"]),DeepData(changed,cfg["training"])
        tr=a.transform(origin)
        for x,y in zip(a.inputs(origin,tr),b.inputs(origin,b.transform(origin))):np.testing.assert_array_equal(x,y)
        restored=a.inputs(origin,tr)[2][:,20]*tr.target_scale+tr.target_mean
        expected=np.median(a.shared.week_references(origin,4),axis=0)
        np.testing.assert_allclose(restored,expected,rtol=0,atol=.001)
        index=pd.date_range(origin,periods=960,freq="15min")
        lag=((index.normalize()-origin).days//7+1)*7
        for week in range(4):self.assertTrue((index-pd.to_timedelta(lag+7*week,unit="D")<origin).all())
        da,db=a.dataset(origin),b.dataset(origin)
        for sa,sb in zip(da,db):
            for x,y in zip(sa,sb):torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_adapted_model_starts_exactly_at_reference_and_has_trainable_residual(self):
        cfg=self.cfg();data=DeepData(fixtures.DeepBackboneTests.frame(self),cfg["training"]);set_seed(42,1)
        name="tide_event_extrema_compact"
        model=build_model(name,data.context,len(data.columns),cfg["architecture"]).eval()
        inputs=[torch.from_numpy(x).unsqueeze(0) for x in data.inputs("2020-04-01",data.transform("2020-04-01"))]
        output=model(*inputs)
        torch.testing.assert_close(output,inputs[2][:,:,20],rtol=0,atol=0)
        (output-inputs[2][:,:,20]-1).square().mean().backward()
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad)>0 for p in model.parameters()))

    def test_compact_mapping_reduces_parameter_count(self):
        cfg=json.loads(Path("baselines/deep/config_optimization_v1.json").read_text(encoding="utf-8"))
        old=effective_config(cfg,"tide_small")
        compact=effective_config(cfg,"tide_event_extrema_compact")
        a=build_model("tide_small",1344,20,old["architecture"])
        b=build_model("tide_event_extrema_compact",1344,23,compact["architecture"])
        self.assertLess(sum(p.numel() for p in b.parameters()),sum(p.numel() for p in a.parameters())/2)

    def test_fixed_auxiliary_ramp(self):
        spec={"auxiliary_warmup_epochs":50,"auxiliary_ramp_epochs":50}
        self.assertEqual(auxiliary_scale(50,spec),0)
        self.assertEqual(auxiliary_scale(75,spec),.5)
        self.assertEqual(auxiliary_scale(100,spec),1)
        self.assertEqual(auxiliary_scale(300,spec),1)

    def test_cosine_ramp_checkpoint_and_evaluation_do_not_change_training(self):
        cfg=self.cfg();name="tide_event_extrema_compact"
        with tempfile.TemporaryDirectory() as temp:
            states=[]
            for changed in [False,True]:
                frame=fixtures.DeepBackboneTests.frame(self)
                if changed:frame.loc[frame.index>=pd.Timestamp("2020-04-01"),"load_kw"]+=10000
                data=DeepData(frame,cfg["training"])
                rows,meta,trained=fit(name,data,"2020-04-01",cfg,Path(temp)/str(changed),"test",fixed_epochs=3,evaluation_origin="2020-04-01")
                reloaded,tr,payload=load_checkpoint(trained.checkpoint)
                states.append(payload["state_dict"])
                x,_=predict(trained.model,data,"2020-04-01",trained.transform);y,_=predict(reloaded,data,"2020-04-01",tr)
                np.testing.assert_array_equal(x,y)
                self.assertEqual(len(rows),3);self.assertEqual(payload["epochs"],3)
                self.assertGreater(rows[0]["learning_rate"],rows[-1]["learning_rate"])
                self.assertEqual([r["auxiliary_scale"] for r in rows],[0,.5,1])
                self.assertIsNotNone(payload["lr_scheduler_state_dict"])
                self.assertFalse(meta["early_stopping"])
            for key in states[0]:torch.testing.assert_close(states[0][key],states[1][key],rtol=0,atol=0)


if __name__=="__main__":unittest.main()
