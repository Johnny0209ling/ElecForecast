import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from baselines.features import BaselineData
from baselines.deep.train import set_seed
from systematic.fitting import samples
from systematic.networks import network
from systematic.queue import PLAN, read, ready, tasks
from tests import test_deep_backbone as fixtures


class SystematicChecks(unittest.TestCase):
    def test_wait_until_verified_report(self):
        plan = read(PLAN)
        with patch('systematic.queue.previous', return_value=({'status':'running'}, {'status':'running'})):
            self.assertFalse(ready(plan))
        with tempfile.TemporaryDirectory() as folder:
            from systematic.queue import sha
            directory = Path(folder)
            hashes = {}
            for ext in ['md','csv','png','pdf']:
                item = directory / ('test.'+ext)
                item.write_text('test')
                hashes[item.name] = sha(item)
            payload = dict(status='completed', stage='4_stratified_analysis', prediction_verification=[{}]*76, artifact_sha256=hashes)
            (directory / ('manifest_'+plan['predecessor']+'.json')).write_text(json.dumps(payload))
            manifest = dict(run_id=plan['predecessor'], status='completed', completed_fits=40, failed=0, completed_stages=[1,2,3,4],
                            configuration={'mode':'controlled_development'}, final_report=folder)
            with patch('systematic.queue.previous',return_value=(manifest,manifest)):
                self.assertTrue(ready(plan))
                item.write_text('broken')
                with self.assertRaises(ValueError):
                    ready(plan)

    def test_same_rows_as_tree_and_no_future_target_leakage(self):
        frame = fixtures.DeepBackboneTests.frame(self)
        cutoff = pd.Timestamp('2020-04-01')
        settings = {'tree_training':dict(history_days=60,origin_stride_days=10,warmup_days=28),
                    'training':dict(history_days=60,origin_stride_days=1,warmup_days=28,context_days=14)}
        other = frame.copy()
        other.loc[other.index >= cutoff, 'load_kw'] = np.nan
        spec = read(PLAN)['models']
        for name in ['mlp27', 'tide2_plain']:
            dataset, outer, transform, meta = samples(frame,cutoff,spec[name],60,settings)
            changed, test, tr, _ = samples(other,cutoff,spec[name],60,settings)
            self.assertEqual(tr,transform)
            for a,b in zip((*dataset.tensors,*outer),(*changed.tensors,*test)):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            if name == 'mlp27':
                x,y = BaselineData(frame,settings['tree_training']).training_data(cutoff)
                self.assertEqual(meta['input_columns'],list(x.columns))
                np.testing.assert_allclose(dataset.tensors[0].numpy()*transform['scale']+transform['mean'],x,atol=.001,rtol=1e-5)
                np.testing.assert_allclose(dataset.tensors[1].flatten().numpy()*transform['target_scale']+transform['target_mean'],y,atol=.001)

    def test_paired_sequence_controls_identical_before_exogenous_learning(self):
        spec = read(PLAN)['models']
        inputs = (torch.randn(2,1344),None,torch.randn(2,960,20),None)
        for name in ['tcn','dlinear','nlinear']:
            set_seed(42,1)
            a = network(spec[name],{})
            set_seed(42,1)
            b = network(spec[name+'_x'],{})
            left = a(*inputs)
            right = b(*inputs)
            self.assertEqual(tuple(right.shape),(2,960))
            torch.testing.assert_close(left,right,atol=0,rtol=0)
            right.square().mean().backward()
            self.assertGreater(b.external.weight.grad.abs().sum().item(),0)

    def test_no_truncated_or_duplicate_scale_windows(self):
        plan = read(PLAN)
        self.assertEqual(len(tasks(plan)),68)
        for name in plan['scale_models']:
            for window in plan['scale_windows']:
                self.assertEqual(sorted(d for _,m,d,w in tasks(plan) if m==name and w==window),[180,365,730])
                self.assertGreaterEqual((pd.to_datetime(window[-8:])-pd.Timestamp('2018-01-01')).days,758)
