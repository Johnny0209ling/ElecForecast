"""Tests for the Round 5 controlled comparisons, without project load data."""
import json
from pathlib import Path
import unittest

import pandas as pd
import torch

from baselines.deep.variants import effective_config
from holiday_experiment.features import holiday_tide
from round4.fit import make_tide
from round5.ablation import contrasts
from round5.model import CalendarTiDE, build_tide
from round5.multiseed import SEEDS, tables as seed_tables
from round5.report import METRICS, aggregate_scores
from round5.run import PLAN, ablation_variants, settings, selected_variants


class Round5Tests(unittest.TestCase):
    def test_seed_statistics_use_three_window_means_and_sample_sd(self):
        scores = pd.DataFrame([
            dict(model_id='round5', seed=seed, window_id=window, truth_signature=window,
                 **dict.fromkeys(METRICS, i + offset))
            for i, seed in enumerate(SEEDS)
            for window, offset in zip(PLAN['windows'], (1, 2, 6))
        ])
        ref = scores.assign(model_id='ours', RMSE=scores.RMSE + 1)
        result = seed_tables(scores, ref)
        summary = result['summary'].set_index('model_id').loc['round5']
        self.assertEqual((summary.RMSE_mean, summary.RMSE_std), (4, 1))
        self.assertEqual(result['paired'].iloc[0].paired_wins, 9)
        self.assertEqual(result['paired'].iloc[0].mean_delta_RMSE, -1)
        with self.assertRaises(ValueError):
            seed_tables(scores, ref.assign(truth_signature='other'))
        for incomplete in (scores.iloc[1:], pd.concat([scores, scores.iloc[:1]])):
            with self.assertRaises(ValueError):
                seed_tables(incomplete, ref)

    def test_original_catboost_matches_round4_and_stays_out_of_ablation(self):
        folder = Path('experiments/round5')
        reference = Path('experiments/round4/ablation')
        expected = pd.read_csv(reference / 'metrics.csv').set_index('model_id').loc['catboost']
        models = pd.read_csv(folder / 'summary.csv').set_index('model_id')
        self.assertEqual(set(models.index), {'catboost', *ablation_variants()})
        windows = pd.read_csv(folder / 'window_metrics.csv')
        tree = windows[windows.model_id == 'catboost']
        self.assertEqual(tree.window_id.tolist(), PLAN['windows'])
        self.assertTrue(tree.history_days.eq(730).all())
        for key in METRICS:
            self.assertAlmostEqual(expected[key], models.loc['catboost', key], places=6)
            self.assertAlmostEqual(expected[key], tree[key].mean(), places=6)
        raw = pd.read_csv(reference / 'curves.csv').query("model_id == 'catboost'")
        curves = pd.read_csv(folder / 'curves.csv')
        self.assertEqual(curves.epoch.tolist(), raw.step.tolist())
        self.assertLess((curves.catboost - raw['mean'].reset_index(drop=True)).abs().max(), 1e-5)
        pairs = pd.read_csv(folder / 'paired.csv')
        self.assertFalse(pairs[['baseline', 'candidate']].eq('catboost').any().any())

    def test_ablation_contrasts_use_same_history_and_equal_window_means(self):
        rows = [dict(model_id=name, window_id=window, **dict.fromkeys(METRICS, error))
                for name, errors in zip(ablation_variants(),
                                        [(10, 30), (11, 25), (8, 24), (6, 18), (5, 13)])
                for window, error in zip(('apr', 'jul'), errors)]
        paired = contrasts(pd.DataFrame(rows))
        means = paired[paired.window_id == 'mean']
        self.assertEqual(list(zip(means.baseline, means.candidate)),
                         [('tide2_plain', 'tide2_event'), ('tide2_plain', 'tide2_holiday'), ('A2', 'B6')])
        for actual, expected in zip(means.RMSE_reduction_pct, (10, 20, 25)):
            self.assertAlmostEqual(actual, expected)

    def test_independent_ablation_controls(self):
        specs = ablation_variants()
        self.assertEqual(list(specs), ['tide2_plain', 'tide2_event', 'tide2_holiday', 'A2', 'B6'])
        flags = [(v.get('event_branch', True), v.get('holiday_features', True),
                  v.get('adapter') == 'holiday_residual') for v in specs.values()]
        self.assertEqual(flags, [(False, False, False), (True, False, False),
                                 (False, True, False), (True, True, False), (True, True, True)])
        self.assertEqual([v['history_days'] for v in specs.values()], [730, 730, 730, 'all', 'all'])

    @torch.no_grad()
    def test_unmodified_controls_reuse_fourth_round(self):
        history, past, future, events = self.inputs(14)
        inputs = history, past[..., :20], future[..., :20], events
        for event in (False, True):
            torch.manual_seed(42)
            old = make_tide(self.arch, {'event': event}).eval()
            torch.manual_seed(42)
            new = build_tide(self.arch, 14, [], event_branch=event, holiday_features=False).eval()
            torch.testing.assert_close(new(*inputs), old(*inputs), rtol=0, atol=0)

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
    def test_calendar_control_starts_as_plain_and_ignores_event_branch(self):
        torch.manual_seed(42)
        plain = make_tide(self.arch, {'event': False}).eval()
        torch.manual_seed(42)
        holiday = build_tide(self.arch, 14, [], event_branch=False).eval()
        history, past, future, events = self.inputs(14)
        expected = plain(history, past[..., :20], future[..., :20], events)
        actual = holiday(history, past, future, events)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(holiday(history, past, future, events * 0), actual,
                                   rtol=0, atol=0)
        self.assertFalse(hasattr(holiday, 'event_adapter'))
        self.assertEqual(sum(p.numel() for p in holiday.parameters()) -
                         sum(p.numel() for p in plain.parameters()), 6)
        holiday.projection.calendar.weight[0, 0] = 1.
        self.assertFalse(torch.equal(holiday(history, past, future, events), actual))

    def test_calendar_control_summary_without_r4(self):
        rows = [dict(model_id='tide2_holiday', window_id=window, oct_1_2_bias_kw=2,
                     oct_1_2_RMSE_kw=3, **dict.fromkeys(METRICS, 1))
                for window in PLAN['windows']]
        result = aggregate_scores(pd.DataFrame(rows), dict(PLAN, smoke=False, holiday_only=True))
        self.assertNotIn('improvement_vs_R4_pct', result)
        self.assertEqual(result.loc['tide2_holiday', 'RMSE'], 1)

    @torch.no_grad()
    def test_round4_equivalence(self):
        torch.manual_seed(42)
        old = holiday_tide(self.arch, dict(event=True)).eval()
        torch.manual_seed(42)
        new = build_tide(self.arch, 14, []).eval()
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
