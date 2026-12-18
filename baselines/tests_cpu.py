"""Logging contracts, reproducibility, and evaluation-only development labels."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from .features import BaselineData
from .cpu_experiment import validate_config, task_valid
from .cpu_logging import FitLog, write_json, plot_fit
from .cpu_models import train_logged, independent_columns


class CPUExperimentTests(unittest.TestCase):
    def data(self, altered=False):
        idx=pd.date_range("2020-01-01",periods=110*96,freq="15min",name="timestamp")
        rng=np.random.default_rng(42);slot=idx.hour*4+idx.minute//15
        frame=pd.DataFrame({"load_kw":1000+100*np.sin(2*np.pi*slot/96)+rng.normal(0,5,len(idx)),
            "tmax_c":25.,"tmin_c":15.,"weather":"晴","state":None,"has_order_record":False},index=idx)
        if altered:frame.loc[frame.index>=pd.Timestamp("2020-04-01"),"load_kw"]+=10000
        return BaselineData(frame,{"history_days":40,"origin_stride_days":10,"warmup_days":28})

    def test_shared_settings_and_alias_are_explicit(self):
        cfg=json.loads(Path("baselines/config_cpu_run.json").read_text(encoding="utf-8"))
        validate_config(cfg)
        self.assertEqual(len(cfg["models"]),8)
        self.assertEqual(cfg["aliases"],{"lightgbm_fixed":"lightgbm"})
        for name in ["lightgbm","xgboost","catboost"]:
            self.assertEqual(cfg["models"][name].get("n_estimators",cfg["models"][name].get("iterations")),300)
        for rejected in [200,1000]:
            cfg["models"]["catboost"]["iterations"]=rejected
            with self.assertRaises(ValueError):validate_config(cfg)

    def test_timestamped_curve_and_nonfinite_json(self):
        with tempfile.TemporaryDirectory() as temp:
            log=FitLog(temp,"development_20200401","20261215T210000+0800_test",interval=2)
            log.record(1,train=10,development=20);log.record(2,train=9,development=19);log.close()
            self.assertTrue(log.curve_path.name.endswith("20261215T210000+0800_test.csv"))
            self.assertEqual(len(pd.read_csv(log.curve_path)),2)
            self.assertTrue(plot_fit(log,"test").exists())
            p=Path(temp)/"metric_timestamp.json";write_json(p,{"undefined":np.nan})
            self.assertIsNone(json.loads(p.read_text())["undefined"])

    def test_training_x_only_rank_selection_removes_redundancy(self):
        x=np.arange(20,dtype=float)
        matrix=np.column_stack([x,x*2,np.sin(x)])
        keep=independent_columns(matrix)
        self.assertEqual(len(keep),2)
        self.assertEqual(np.linalg.matrix_rank(matrix[:,keep]),2)

    def test_closed_form_has_metrics_but_no_fake_iteration_curve(self):
        with tempfile.TemporaryDirectory() as temp:
            log=FitLog(temp,"test","timestamp")
            p,meta=train_logged("ridge",self.data(),"2020-04-01",{"alpha":1.,"solver":"svd"},42,1,log)
            log.close()
            self.assertEqual(len(p),960)
            self.assertFalse(log.curve_path.exists())
            self.assertEqual(meta["loss_kind"],"not_applicable_no_iterative_training")
            self.assertFalse(list(Path(temp).glob("model_*")))

    def test_all_boosters_log_each_round_and_do_not_learn_from_development_truth(self):
        grids={"lightgbm":{"n_estimators":5,"learning_rate":.03,"max_depth":3,"num_leaves":7},
               "xgboost":{"n_estimators":5,"learning_rate":.03,"max_depth":3},
               "catboost":{"iterations":5,"learning_rate":.03,"depth":3,"bootstrap_type":"No","random_strength":0.}}
        with tempfile.TemporaryDirectory() as temp:
            for name,params in grids.items():
                with self.subTest(name=name):
                    results=[]
                    for altered in [False,True]:
                        log=FitLog(Path(temp)/name/str(altered),"test","timestamp")
                        try:
                            pred,meta=train_logged(name,self.data(altered),"2020-04-01",params,42,1,log)
                        finally:
                            log.close()
                        results.append(pred.to_numpy())
                        curves=pd.read_csv(log.curve_path)
                        self.assertEqual(curves.iteration.tolist(),[1,2,3,4,5])
                        self.assertTrue(curves.train_rmse_kw.notna().all() and curves.development_rmse_kw.notna().all())
                        self.assertEqual(meta["actual_iterations"],5)
                        self.assertFalse(list(log.directory.glob("model_*")))
                    np.testing.assert_allclose(results[0],results[1],rtol=0,atol=1e-9)

    def test_sarimax_records_likelihood_and_converges(self):
        with tempfile.TemporaryDirectory() as temp:
            log=FitLog(temp,"test","timestamp")
            try:
                pred,meta=train_logged("sarimax_fourier",self.data(),"2020-04-01",{"ar_order":1,"maxiter":1000},42,1,log)
            finally:
                log.close()
            self.assertTrue(meta["converged"])
            self.assertFalse(list(Path(temp).glob("model_*")))
            self.assertEqual(len(pred),960)
            curve=pd.read_csv(log.curve_path)
            self.assertEqual(len(curve),meta["actual_iterations"])
            self.assertTrue(np.isfinite(curve.negative_loglik_per_grid_point).all())

    def test_corrupted_completed_artifact_is_not_resumed(self):
        from src.data_audit import digest
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);artifact=p/"metric_timestamp.json";write_json(artifact,{"value":1})
            marker=p/"success_timestamp.json";write_json(marker,{"artifact_sha256":{artifact.name:digest(artifact)}})
            self.assertTrue(task_valid({"success":marker,"folder":p}))
            write_json(artifact,{"value":2})
            self.assertFalse(task_valid({"success":marker,"folder":p}))


if __name__=="__main__":unittest.main()
