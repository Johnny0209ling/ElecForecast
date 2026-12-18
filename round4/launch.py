"""Set reproducibility flags before loading Python numerical libraries."""
import os
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    env = dict(os.environ, PYTHONHASHSEED='42', CUDA_VISIBLE_DEVICES='',
               MPLBACKEND='Agg', PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[var] = '4'
    raise SystemExit(subprocess.call([sys.executable, '-m', 'round4.run', *sys.argv[1:]],
                                    env=env, cwd=Path(__file__).resolve().parents[1]))
