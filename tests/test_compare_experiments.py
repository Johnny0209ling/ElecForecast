"""Statistical contracts for fixed-window, early-stopped experiment comparison."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from compare_experiments import Run,Inputs,aggregate_panel,common_windows,phase_summaries,select_runs,summarize_final,with_unified_outer
from src.validation_protocol import evaluate_forecast


class ExperimentComparisonTests(unittest.TestCase):
    def curve_records(self):
        rows=[]
        values={('a','w1'):[10,8,6,5],('a','w2'):[20,18,16],('b','w1'):[12,9,7],('b','w2'):[22,19]}
        for (model,window),ys in values.items():
            for step,value in enumerate(ys,1):
                rows.append({'model_id':model,'window_id':window,'step':step,'value':value,
                             'metric':'evaluation_RMSE','panel':'deep_inner','step_unit':'epoch'})
        return pd.DataFrame(rows)

    def run_record(self,family,run_id,start,protocol='same',mode='pilot',status='completed'):
        return Run(family,Path(run_id),{'run_id':run_id,'started_local':start,'status':status,
             'protocol_manifest_sha256':protocol,'configuration':{'seed':42,'mode':mode,'models':{'model':{}}}})

    def test_fixed_population_mean_and_no_early_stop_forward_fill(self):
        result=aggregate_panel(self.curve_records())
        row=result.loc[result.model_id.eq('a')&result.step.eq(1)].iloc[0]
        self.assertEqual(row['mean'],15)
        self.assertAlmostEqual(row.std_across_windows,10/np.sqrt(2))
        self.assertTrue(result.last_common_step.eq(2).all())
        self.assertTrue(result.loc[result.step.gt(2),'mean'].isna().all())
        b3=result.loc[result.model_id.eq('b')&result.step.eq(3)].iloc[0]
        self.assertEqual(b3.available_windows,1)
        self.assertFalse(b3.complete_population)

    def test_missing_curve_window_or_gapped_prefix_is_rejected(self):
        records=self.curve_records()
        missing=records.loc[~(records.model_id.eq('b')&records.window_id.eq('w2'))]
        with self.assertRaises(ValueError):aggregate_panel(missing)
        gapped=records.loc[~(records.model_id.eq('a')&records.window_id.eq('w1')&records.step.eq(2))]
        with self.assertRaises(ValueError):aggregate_panel(gapped)

    def test_partial_phase_is_not_presented_as_complete_phase_mean(self):
        _,phases=phase_summaries(aggregate_panel(self.curve_records()))
        first=phases.loc[phases.phase_start.eq(1)]
        self.assertTrue(first.observed_steps.eq(2).all())
        self.assertTrue(first.phase_mean.isna().all())
        self.assertFalse(first.phase_complete.any())

    def test_selection_is_latest_compatible_completed_not_best_or_smoke(self):
        cpu=self.run_record('baseline','cpu','2026-01-01')
        old=self.run_record('deep','old_best_score','2026-01-02')
        latest=self.run_record('deep','new_worse_score','2026-01-03')
        smoke=self.run_record('deep','smoke','2026-01-04',mode='smoke')
        incomplete=self.run_record('deep','running','2026-01-05',status='running')
        a,b=select_runs([cpu,old,latest,smoke,incomplete])
        self.assertEqual(a.run_id,'cpu');self.assertEqual(b.run_id,'new_worse_score')
        with self.assertRaises(ValueError):select_runs([cpu,old],deep_id='missing')
        incompatible=self.run_record('deep','different','2026-01-05',protocol='other')
        with self.assertRaises(ValueError):select_runs([cpu,incompatible])

    def test_window_intersection_does_not_mix_different_evaluation_populations(self):
        with tempfile.TemporaryDirectory() as temp:
            runs=[]
            for family,ids in [('baseline',['w1','w2']),('deep',['w2'])]:
                run=self.run_record(family,family,'2026-01-01')
                run.folder=Path(temp)/family;run.folder.mkdir()
                (run.folder/f'manifest_{run.run_id}.json').write_text(json.dumps(run.manifest),encoding='utf-8')
                pd.DataFrame({'window_id':ids,'role':'development','origin':['2020-01-01' if x=='w1' else '2020-04-01' for x in ids]}).to_csv(run.folder/f'windows_{run.run_id}.csv',index=False)
                runs.append(run)
            common,sets=common_windows(runs,Inputs())
            self.assertEqual(common.window_id.tolist(),['w2'])
            self.assertEqual(list(map(len,sets)),[2,1])

    def test_mean_window_RMSE_is_distinct_from_pooled_RMSE(self):
        scores=[];predictions=[];days=[]
        for origin,error in [('2020-01-01',10.),('2020-04-01',20.)]:
            idx=pd.date_range(origin,periods=960,freq='15min')
            actual=pd.Series(1000.,index=idx);pred=actual+error
            score,daily=evaluate_forecast(actual,pred)
            score.update(model_id='test',window_id=origin,seconds=1,seed=42,family='deep',run_id='example')
            scores.append(score);daily['model_id']='test';days.append(daily)
            predictions.append(pd.DataFrame({'model_id':'test','actual_load_kw':actual.to_numpy(),'predicted_load_kw':pred.to_numpy()}))
        summary=summarize_final(pd.DataFrame(scores),pd.concat(predictions),pd.concat(days))
        self.assertEqual(summary.loc['test','mean_window_RMSE'],15.)
        self.assertAlmostEqual(summary.loc['test','pooled_RMSE'],np.sqrt(250))

    def test_unified_plot_only_combines_same_outer_evaluation_not_inner(self):
        rows=[]
        for family,stage,split,panel in [('baseline','outer','outer_development','tree_outer'),
                                         ('deep','inner','inner_validation','deep_inner'),
                                         ('deep','outer','outer_development','deep_outer')]:
            for window in ['w1','w2']:
                for step in [1,2]:
                    rows.append({'family':family,'model_id':family,'stage':stage,'evaluation_split':split,
                        'panel':panel,'metric':'evaluation_RMSE','step_unit':'epoch' if family=='deep' else 'boosting_round',
                        'window_id':window,'step':step,'value':10.})
        source=pd.DataFrame(rows)
        result=with_unified_outer(source)
        unified=result.loc[result.panel.eq('all_models_outer_evaluation')]
        self.assertEqual(len(unified),8)
        self.assertTrue(unified.stage.eq('outer').all())
        self.assertEqual(set(unified.family),{'baseline','deep'})
        self.assertTrue(aggregate_panel(unified).last_common_step.eq(2).all())
        old_only=source.loc[~source.panel.eq('deep_outer')]
        self.assertEqual(len(with_unified_outer(old_only)),len(old_only))


if __name__=='__main__':unittest.main()
