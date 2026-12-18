"""Controlled factors, bounded residuals, independent scores and legal diagnostics."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from baselines.deep.controlled import validate_plan,process_alive
from baselines.deep.controlled_report import checked_prediction,stratify_prediction,paired_comparisons
from baselines.deep.data import DeepData
from baselines.deep.models import build_model
from baselines.deep.train import set_seed,fit,predict,load_checkpoint
from baselines.deep.variants import effective_config
from tests import test_deep_backbone as fixtures


class ControlledFollowupTests(unittest.TestCase):
    def config(self):
        return json.loads(Path('baselines/deep/config_controlled_v2.json').read_text(encoding='utf-8'))

    def test_predeclared_plan_and_single_setting_regularization(self):
        cfg=self.config();self.assertTrue(validate_plan(cfg))
        self.assertEqual(len(cfg['models'])*len(cfg['windows']),40)
        self.assertEqual(cfg['stages'][-1]['models'],[])
        small=effective_config(cfg,'tide_capacity');wd=effective_config(cfg,'tide_weight_decay');drop=effective_config(cfg,'tide_dropout')
        self.assertEqual(small['architecture'],wd['architecture'])
        a,b=deepcopy(small['optimizer']),deepcopy(wd['optimizer']);a.pop('weight_decay');b.pop('weight_decay');self.assertEqual(a,b)
        a,b=deepcopy(small['architecture']),deepcopy(drop['architecture']);a.pop('dropout');b.pop('dropout');self.assertEqual(a,b)
        self.assertEqual(small['optimizer'],drop['optimizer'])
        changed=deepcopy(cfg);changed['stages'][1]['models'].append('tide_control')
        with self.assertRaises(ValueError):validate_plan(changed)
        self.assertNotIn('tide_control',cfg['save_weights_for_models'])
        self.assertTrue(process_alive(os.getpid()))

    def test_periodic_input_only_does_not_add_output_reference(self):
        cfg=self.config();a=effective_config(cfg,'periodic_input');b=effective_config(cfg,'periodic_residual');c=effective_config(cfg,'periodic_bounded')
        self.assertTrue(a['training']['reference_features']);self.assertNotIn('reference_index',a['architecture'])
        self.assertEqual(b['architecture']['reference_index'],20)
        self.assertEqual(b['optimizer'],c['optimizer']);self.assertEqual(b['training'],c['training'])
        x,y=deepcopy(b['architecture']),deepcopy(c['architecture']);y.pop('reference_residual_bound');self.assertEqual(x,y)

    def test_bound_preserves_reference_initialization_and_caps_large_corrections(self):
        cfg=effective_config(self.config(),'periodic_bounded');cfg['training'].update(context_days=2,history_days=20)
        data=DeepData(fixtures.DeepBackboneTests.frame(self),cfg['training']);set_seed(42,1)
        model=build_model('periodic_bounded',data.context,len(data.columns),cfg['architecture']).eval()
        inputs=[torch.from_numpy(x).unsqueeze(0) for x in data.inputs('2020-04-01',data.transform('2020-04-01'))]
        reference=inputs[2][:,:,20]
        torch.testing.assert_close(model(*inputs),reference,rtol=0,atol=0)
        with torch.no_grad():model.linear_residual[-1].bias.fill_(100)
        correction=model(*inputs)-reference
        self.assertLessEqual(float(correction.abs().max().detach()),.500001)
        torch.testing.assert_close(correction,torch.full_like(correction,.5),atol=1e-6,rtol=0)
        invalid=dict(cfg['architecture']);invalid.pop('reference_index')
        with self.assertRaises(ValueError):build_model('periodic_bounded',data.context,len(data.columns),invalid)

    def test_bounded_checkpoint_and_future_truth_independence(self):
        cfg=effective_config(self.config(),'periodic_bounded');cfg['threads']=1
        cfg['training'].update(context_days=2,history_days=12)
        cfg['optimizer'].update(max_epochs=3,schedule_epochs=3,batch_size=8)
        states=[]
        with tempfile.TemporaryDirectory() as temp:
            for changed in [False,True]:
                frame=fixtures.DeepBackboneTests.frame(self)
                if changed:frame.loc[frame.index>=pd.Timestamp('2020-04-01'),'load_kw']+=10000
                data=DeepData(frame,cfg['training'])
                rows,meta,trained=fit('periodic_bounded',data,'2020-04-01',cfg,Path(temp)/str(changed),'test',fixed_epochs=3,evaluation_origin='2020-04-01')
                loaded,tr,payload=load_checkpoint(trained.checkpoint);states.append(payload['state_dict'])
                a,_=predict(loaded,data,'2020-04-01',tr);b,_=predict(trained.model,data,'2020-04-01',trained.transform)
                np.testing.assert_array_equal(a,b);self.assertEqual(len(rows),3);self.assertFalse(meta['early_stopping'])
            for key in states[0]:torch.testing.assert_close(states[0][key],states[1][key],rtol=0,atol=0)

    def test_independent_score_rejects_wrong_truth_and_grid(self):
        frame=fixtures.DeepBackboneTests.frame(self);index=pd.date_range('2020-04-01',periods=960,freq='15min',name='timestamp')
        actual=frame.load_kw.reindex(index)
        prediction=pd.DataFrame({'timestamp':index,'actual_load_kw':actual.to_numpy(),'predicted_load_kw':actual.to_numpy()+10})
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'prediction.csv';prediction.to_csv(path,index=False)
            score,_,_,proof=checked_prediction(path,frame,index[0]);self.assertAlmostEqual(score['RMSE'],10);self.assertEqual(proof['points'],960)
            prediction.loc[0,'actual_load_kw']+=100;prediction.to_csv(path,index=False)
            with self.assertRaises(AssertionError):checked_prediction(path,frame,index[0])
            prediction=prediction.iloc[::-1];prediction.to_csv(path,index=False)
            with self.assertRaises(ValueError):checked_prediction(path,frame,index[0])

    def test_strata_counts_and_past_only_jump_threshold(self):
        frame=fixtures.DeepBackboneTests.frame(self);index=pd.date_range('2020-04-01',periods=960,freq='15min',name='timestamp')
        prediction=pd.DataFrame({'actual_load_kw':frame.load_kw.reindex(index),'predicted_load_kw':frame.load_kw.reindex(index)+10})
        original=stratify_prediction(frame,prediction,index[0],60)
        changed=frame.copy();changed.loc[changed.index>=index[0],'load_kw']+=100000
        repeated=stratify_prediction(changed,prediction,index[0],60)
        a=[r['jump_threshold_kw'] for r in original if r['dimension']=='load_jump']
        b=[r['jump_threshold_kw'] for r in repeated if r['dimension']=='load_jump']
        self.assertEqual(a[0],b[0])
        days=[r for r in original if r['dimension']=='horizon_day'];self.assertEqual(len(days),10)
        self.assertTrue(all(r['valid_points']==96 for r in days))

    def test_paired_summary_uses_same_windows_and_reports_wins(self):
        scores=pd.DataFrame([{'model_id':m,'window_id':w,'RMSE':r} for m,w,r in [('tide_control','a',10),('tide_control','b',30),('tide_capacity','a',12),('tide_capacity','b',20)]])
        result=paired_comparisons(scores,self.config(),{'tide_control','tide_capacity'}).iloc[0]
        self.assertEqual(result.windows_won,1);self.assertAlmostEqual(result.RMSE_reduction_pct,20)
        with self.assertRaises(ValueError):paired_comparisons(scores.iloc[:-1],self.config(),{'tide_control','tide_capacity'})


if __name__=='__main__':unittest.main()
