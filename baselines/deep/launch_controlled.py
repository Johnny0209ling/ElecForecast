"""Start the controlled follow-up with CPU/hash-seed settings fixed at process start."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('config_controlled_v2.json'))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--check-config',action='store_true')
    parser.add_argument('--run-id')
    parser.add_argument('--resume')
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    env=os.environ.copy()
    env.update(PYTHONHASHSEED=str(cfg['seed']),CUDA_VISIBLE_DEVICES='',PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8',MPLBACKEND='Agg')
    for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        env[name]=str(cfg['threads'])
    command=[sys.executable,'-m','baselines.deep.controlled','--config',str(args.config.resolve())]
    for flag in ['smoke','check_config']:
        if getattr(args,flag):command.append('--'+flag.replace('_','-'))
    for flag in ['run_id','resume']:
        if getattr(args,flag):command += ['--'+flag.replace('_','-'),getattr(args,flag)]
    return subprocess.call(command,cwd=Path(__file__).resolve().parents[2],env=env)


if __name__=='__main__':raise SystemExit(main())
