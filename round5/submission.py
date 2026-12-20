"""Fill a copy of the audited load template and derive peaks from the submitted values."""
import csv
import json

import numpy as np
import pandas as pd

from baselines.cpu_logging import write_json
from baselines.features import target_index
from round5.run import ROOT
from src.data_audit import save_csv
from src.validation_protocol import daily_extrema


def format_submission(template, pred):
    grid = target_index(pd.Timestamp('2021-09-01'))
    if not pred.index.equals(grid) or not np.isfinite(pred).all() or (pred < 0).any():
        raise ValueError('Invalid final prediction grid or values')
    lines = template.read_bytes().splitlines(keepends=True)
    rows = list(csv.reader(line.decode('gb18030') for line in lines))
    if len(rows) != 961 or len(rows[0]) != 2:
        raise ValueError('Unexpected template shape')
    for i, (stamp, value) in enumerate(pred.items(), 1):
        line = lines[i].rstrip(b'\r\n')
        if (len(rows[i]) != 2 or rows[i][1] or not line.endswith(b',')
                or pd.Timestamp(rows[i][0].strip()) != stamp):
            raise ValueError(f'Unexpected template row {i}')
        lines[i] = line + repr(float(value)).encode('ascii') + lines[i][len(line):]
    return b''.join(lines)


def export(out, cfg, pred, meta):
    manifest = json.loads((ROOT / cfg['audit_run'] / 'manifest.json').read_text(encoding='utf8'))
    template = ROOT / manifest['config']['data_root'] / manifest['sources']['test_load']['file']
    tmp = out / 'submission.tmp'
    tmp.write_bytes(format_submission(template, pred))
    submitted = pd.read_csv(tmp, encoding='gb18030', float_precision='round_trip')
    np.testing.assert_array_equal(submitted.iloc[:, 1], pred.to_numpy())
    daily = daily_extrema(pd.Series(np.nan, index=pred.index), pred)
    cols = ['date', 'pred_max_kw', 'pred_max_time', 'pred_min_kw', 'pred_min_time']
    save_csv(daily[cols], out / 'daily_extrema.csv')
    save_csv(pred.rename_axis('timestamp').reset_index(), out / 'predictions.csv')
    write_json(out / 'fit.json', meta)
    tmp.replace(out / 'submission.csv')
