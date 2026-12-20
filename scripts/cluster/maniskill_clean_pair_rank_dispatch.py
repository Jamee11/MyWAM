"""Reuse the stored four-rank Slurm entry without changing its job identity."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def clean_child_environment(environment):
    exact = {'RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
             'GROUP_WORLD_SIZE', 'ROLE_RANK', 'ROLE_WORLD_SIZE', 'ROLE_NAME',
             'MASTER_ADDR', 'MASTER_PORT'}
    return {k:v for k,v in environment.items()
            if k not in exact and not k.startswith('TORCHELASTIC_')}


def main():
    assert os.environ['SLURM_JOB_ID']=='1339462'
    rank=int(os.environ['LOCAL_RANK'])
    report=ROOT/'outputs/maniskill_clean_pair/job1339462'
    report.mkdir(parents=True,exist_ok=True)
    done=report/'pair_exit.json'
    if rank==0:
        if done.exists():raise RuntimeError('Existing pair result: inspect it before rerunning')
        code=1
        try:
            env=clean_child_environment(os.environ)
            print('JOB1339462_DISPATCH_CLEAN_PAIR',flush=True)
            code=subprocess.run(['bash',str(ROOT/'scripts/cluster/launch_maniskill_clean_pair_job1339462.sh')],env=env).returncode
        finally:
            done.with_suffix('.tmp').write_text(json.dumps(dict(returncode=code))+'\n')
            done.with_suffix('.tmp').replace(done)
    else:
        # The outer ranks do no CUDA work; rank0 starts each fresh four-rank trainer in this step.
        while not done.exists():time.sleep(2)
        code=json.loads(done.read_text())['returncode']
    # Keep every outer rank alive, including after failure, so torchrun retains the Slurm step.
    if os.environ.get('OPENWAM_KEEP_ALLOCATION','1')=='1':
        print(f'Rank {rank}: training ended with status={code}; keeping allocation until Slurm deadline or scancel.',flush=True)
        while True:time.sleep(60)
    raise SystemExit(code if code>=0 else 1)


if __name__=='__main__':main()
