"""Tests for the Round 5 controlled comparisons, without project load data."""
import json
from pathlib import Path
import unittest

import pandas as pd
import torch

from baselines.deep.variants import effective_config
from holiday_experiment.features import holiday_tide
from round5.model import CalendarTiDE
from round5.report import METRICS, aggregate_scores
from round5.run import PLAN, settings, selected_variants


class Round5Tests(unittest.TestCase):
    def test_selected_progress_before_and_after_a2(self):
        cfg = dict(PLAN, selected=True, smoke=False)
        scores = pd.DataFrame([
            dict(model_id=name, window_id=window, oct_1_2_bias_kw=0, oct_1_2_RMSE_kw=1,
                 **dict.fromkeys(METRICS, error))
            for name, error in [('R4', 10), ('A2', 8), ('B6', 6)]
            for window in PLAN['windows']
        ])
        first = aggregate_scores(scores[scores.model_id == 'R4'], cfg)
        self.assertNotIn('improvement_vs_A2_pct', first)
        self.assertEqual(first.loc['R4', 'improvement_vs_R4_pct'], 0)
        final = aggregate_scores(scores, cfg)
        self.assertAlmostEqual(final.loc['B6', 'improvement_vs_A2_pct'], 25)

    def test_report_models(self):
        variants = selected_variants()
        self.assertEqual(list(variants), ['R4', 'A2', 'B6'])
        self.assertEqual(variants['R4'], PLAN['variants']['R4'])
        self.assertEqual(variants['A2'], PLAN['variants']['A2'])
        self.assertEqual(variants['B6'], dict(variants['A2'], objective='mse',
                                              adapter='holiday_residual'))

    @classmethod
    def setUpClass(cls):
        base = json.loads(Path('baselines/deep/config_controlled_v2.json').read_text(encoding='utf8'))
        cls.arch = effective_config(base, 'tide_weight_decay')['architecture']

    def test_history_and_warmup(self):
        specs = PLAN['variants']
        start = pd.Timestamp('2018-01-01')
        for month in (4, 7, 10):
            origin = pd.Timestamp(2020, month, 1)
            for name in ('A2', 'A3'):
                length = settings(specs[name], start, origin)['history_days']
                self.assertEqual(origin - pd.Timedelta(days=length), pd.Timestamp('2018-01-29'))
            for name in ('R4', 'A1', 'A4'):
                self.assertEqual(settings(specs[name], start, origin)['history_days'], 730)
        with self.assertRaises(ValueError):
            settings(specs['A1'], start, pd.Timestamp('2020-01-01'))

    @staticmethod
    def inputs(days):
        return (torch.randn(2, days * 96), torch.randn(2, days * 96, 23),
                torch.randn(2, 960, 23), torch.ones(2, 960, 3))

    @torch.no_grad()
    def test_round4_equivalence(self):
        torch.manual_seed(42)
        old = holiday_tide(self.arch, dict(event=True)).eval()
        torch.manual_seed(42)
        new = CalendarTiDE(self.arch, 14, []).eval()
        inputs = self.inputs(14)
        torch.testing.assert_close(new(*inputs), old(*inputs), rtol=0, atol=0)

    @torch.no_grad()
    def test_profile_alignment_and_initial_prediction(self):
        torch.manual_seed(42)
        a1 = CalendarTiDE(self.arch, 28, []).eval()
        torch.manual_seed(42)
        a4 = CalendarTiDE(self.arch, 28, [7, 14, 28]).eval()
        inputs = self.inputs(28)
        expected = a1(*inputs)
        self.assertEqual(tuple(expected.shape), (2, 960))
        torch.testing.assert_close(a4(*inputs), expected, rtol=0, atol=0)
        a4.adjust.weight[1, 0] = 1.
        expected[:, 96:192] += inputs[0][:, -672:].reshape(2, 7, 96).mean(1)
        torch.testing.assert_close(a4(*inputs), expected)

    def test_no_unavailable_scale(self):
        with self.assertRaises(ValueError):
            CalendarTiDE(self.arch, 14, [28])
