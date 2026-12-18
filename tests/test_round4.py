import json
from pathlib import Path
import unittest

import torch
from round4.fit import make_tide
from round4.run import jobs, PLAN
from baselines.deep.models import loss_terms


class FourthRound(unittest.TestCase):
    def test_no_repeated_anchor_or_other_windows(self):
        cfg = json.loads(PLAN.read_text(encoding='utf8'))
        tasks = jobs(dict(cfg, smoke=False))
        self.assertEqual(len(tasks), 21)
        self.assertEqual(sum(s == 'benchmark' for s, _, _ in tasks), 12)
        self.assertNotIn(cfg['reuse'], [n for _, n, _ in tasks])
        self.assertEqual({w for _, _, w in tasks}, {'development_20200401','development_20200701','development_20201001'})
        self.assertEqual({(x['event'],x['max_weight'],x['min_weight']) for x in cfg['ablation'].values()},
                         {(True,0.,0.),(False,.03,.03),(True,.03,.03)})

    def test_gate_and_reproducible_backbone(self):
        arch = dict(width=16, projection_dim=2, decoder_dim=2, dropout=.1, linear_residual_rank=8,
                    encoder_layers=1, decoder_layers=1, event_hidden=16, temporal_hidden=8)
        torch.manual_seed(42)
        a = make_tide(arch, dict(event=False)).eval()
        torch.manual_seed(42)
        b = make_tide(arch, dict(event=True)).eval()
        self.assertIsInstance(b.backbone.projection.norm, torch.nn.Identity)
        data = [torch.randn(1,1344),torch.randn(1,1344,20),torch.randn(1,960,20),torch.zeros(1,960,3)]
        data[-1][0,50,1] = 1.
        with torch.no_grad():
            y = a(*data)
            torch.testing.assert_close(y, b(*data), rtol=0, atol=0)
            b.event_adapter[-1].bias.fill_(1.)
            shift = b(*data)-y
            torch.testing.assert_close(shift, data[-1].sum(-1))

    def test_partial_day_is_excluded(self):
        pred = torch.zeros(1,960)
        mask = torch.ones_like(pred)
        mask[0,0] = 0.
        pred[0,1] = 100.
        pred[0,96] = 3.
        pred[0,97] = -6.
        point, peak, valley = loss_terms(pred,torch.zeros_like(pred),mask,mask,torch.ones(1,10))
        self.assertAlmostEqual(point.item(),10045/959,places=5)
        self.assertEqual(peak.item(),1.)
        self.assertEqual(valley.item(),4.)
