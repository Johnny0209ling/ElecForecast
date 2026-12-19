"""Reuse validated training functions with explicit final-weight policy."""
from copy import deepcopy
import time

import pandas as pd

from baselines.cpu_logging import FitLog, plot_fit
from baselines.cpu_models import train_logged
from baselines.deep.data import DeepData
from baselines.deep.train import fit as fit_original, predict
from holiday_experiment.features import HolidayCalendar, HolidayDeepData
from holiday_experiment.run import outputs, train_tide
from round4.fit import tree_data
from round4.run import read


def train(frame, origin, model, seed, window, cfg, original, folder, stamp, progress):
    prefix = f'730d_{window}_{stamp}'
    settings = deepcopy(cfg)
    settings['seed'] = seed
    started = time.perf_counter()
    if model == 'ours':
        pred, meta = train_tide(HolidayDeepData(frame,settings['training'],HolidayCalendar()),
                               origin,settings,folder,prefix,progress)
    elif model == 'tide_original':
        options = deepcopy(original)
        options.update(seed=seed, threads=4, device='cpu',save_weights_for_models=[])
        options['training']['history_days'] = 730
        options['optimizer']['max_epochs'] = settings['epochs']
        name = 'tide_control'
        options['architecture']['model_family'] = 'tide_small'
        _, meta, fitted = fit_original(name,DeepData(frame,options['training']),origin,options,folder,prefix,
                                      fixed_epochs=settings['epochs'],
                                      evaluation_origin=origin,
                                      progress=lambda row:progress(row['epoch']))
        data = DeepData(frame,options['training'])
        pred, _ = predict(fitted.model,data,origin,fitted.transform)
        meta.update(history_days=730,smoke=settings['smoke'],weights_saved=False)
    else:
        data = tree_data(frame,origin,settings)
        params = (settings['tree_parameters']['catboost'].copy() if model == 'catboost'
                  else {'alpha':1.,'solver':'svd'} if model == 'ridge'
                  else {'ar_order':1,'maxiter':300})
        if model == 'catboost':
            params['iterations'] = settings['epochs']

        class ProgressLog(FitLog):
            def record(self, iteration, *args, **kwargs):
                super().record(iteration,*args,**kwargs)
                if iteration % 10 == 0 or iteration == 1:
                    progress(iteration)

        log = ProgressLog(folder,'730d_'+window,stamp,interval=10)
        try:
            series, meta = train_logged(model,data,origin,params,seed,4,log)
        finally:
            log.close()
        plot_fit(log,model)
        pred = series.to_numpy()
        _, targets = data.training_data(origin)
        meta.update(history_days=730,smoke=settings['smoke'],weights_saved=False,early_stopping=False,
                    unique_training_labels=targets.index.nunique(),
                    epochs=settings['epochs'] if model=='catboost' else None)
    meta.update(seconds=time.perf_counter()-started,seed=seed)
    idx = pd.date_range(origin,periods=960,freq='15min',name='timestamp')
    outputs(folder,prefix,pred,meta,frame.load_kw.reindex(idx))
