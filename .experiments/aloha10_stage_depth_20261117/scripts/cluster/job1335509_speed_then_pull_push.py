"""Continue the existing allocation after Pi05: bounded speed sweep, then one training epoch."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
OPENPI = ROOT.parent/'openpi'
CODE = ROOT/'.experiments/sidecar_speed_then_pull_push_20261113'
REPORT = ROOT/'outputs/a100_sidecar_speed_job1335509'
JOB = '1335509'


def benchmark():
    strategies = ('eager', 'ffn', 'sidecar', 'full_default')
    visible = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(visible) == 4
    workers = []
    deadline=time.monotonic()+20*60
    for index, strategy in enumerate(strategies):
        # Limit concurrent CPU construction of two full models under the240G allocation.
        while sum(p.poll() is None for p in workers)>=2 and time.monotonic()<deadline:
            time.sleep(3)
        if time.monotonic()>=deadline:break
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=visible[index],PYTHONUNBUFFERED='1',
                   OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',
                   HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_ENDPOINT='https://hf-mirror.com',
                   TORCH_EXTENSIONS_DIR=str(CODE/'.cache/torch_extensions'),
                   TORCHINDUCTOR_CACHE_DIR=str(CODE/'.cache'/f'inductor_speed_{strategy}'))
        env.pop('PYTHONPATH',None)
        command = [str(ROOT/'.venv/bin/python'),str(CODE/'scripts/benchmark_sidecar_a100.py'),
                   '--checkpoint',str(REPORT/'checkpoint'),
                   '--manifest',str(ROOT/'datasets/maniskill_train16k_rgb_only_20261107/manifest.pull_push_train_20261113.json'),
                   '--output',str(REPORT/strategy),'--strategy',strategy]
        with (REPORT/f'{strategy}.log').open('a') as log:
            worker=subprocess.Popen(command,cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        workers.append(worker)
    while any(p.poll() is None for p in workers) and time.monotonic()<deadline:
        time.sleep(5)
    for worker in workers:
        if worker.poll() is None:
            os.killpg(worker.pid,signal.SIGTERM)
    for worker in workers:
        try:worker.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(worker.pid,signal.SIGKILL);worker.wait()
    trials=[]
    for strategy,worker in zip(strategies,workers):
        directory=REPORT/strategy
        path=directory/'result.json'
        if not path.exists():path=directory/'progress.json'
        if path.exists():
            report=json.loads(path.read_text())
            for variant in report['variants']:
                trials.append(dict(strategy=strategy,**variant))
    summary=dict(worker_returncodes=dict(zip(strategies,[p.returncode for p in workers])),
                 measured_trials=len(trials),trials=trials,
                 scope='Single-A100 batch1 full Guide+Sidecar generation; fastest measured, not theoretical bound',
                 action_rate_is_chunk_amortized_not_feedback_rate=True)
    if trials:
        summary['fastest_any_settings']=min(trials,key=lambda v:v['median_seconds'])
        main=[v for v in trials if v['denoise_steps']==10 and v.get('compile_equivalence_passed')]
        exact=[v for v in main if not v['velocity_cache']]
        if main:summary['fastest_10step']=min(main,key=lambda v:v['median_seconds'])
        if exact:summary['fastest_10step_without_velocity_cache']=min(exact,key=lambda v:v['median_seconds'])
    (REPORT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('BENCHMARK_FINISHED',json.dumps({k:v for k,v in summary.items() if k!='trials'}),flush=True)


def main():
    import sys
    if '--benchmark-worker' in sys.argv:
        benchmark();return
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/'watcher.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        exit_file=OPENPI/'setup_reports/piper_acc4_job1335509/exit.json'
        while not exit_file.exists():
            state=subprocess.check_output(['squeue','-h','-j',JOB,'-o','%T'],text=True).strip()
            if state!='RUNNING':raise RuntimeError(f'Pi05 not finished; allocation state={state!r}')
            print('WAITING_FOR_PI05_SUCCESS',datetime.datetime.now().isoformat(),flush=True)
            time.sleep(30)
        assert json.loads(exit_file.read_text())['returncode']==0, 'Pi05 did not finish successfully'
        command=['srun',f'--jobid={JOB}','-N1','-n1','-c24','--gres=gpu:4','--immediate=60','--unbuffered']
        (REPORT/'status.json').write_text(json.dumps(dict(stage='benchmark'))+'\n')
        with (REPORT/'srun_benchmark.log').open('a') as log:
            result=subprocess.run(command+['python3',str(Path(__file__).resolve()),'--benchmark-worker'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        # A benchmark compile failure must not waste the remaining training allocation.
        (REPORT/'benchmark_exit.json').write_text(json.dumps(dict(returncode=result.returncode))+'\n')
        (REPORT/'status.json').write_text(json.dumps(dict(stage='pull_push_training'))+'\n')
        with (REPORT/'srun_training.log').open('a') as log:
            result=subprocess.run(command+['bash',str(ROOT/'scripts/cluster/launch_maniskill_pull_push_job1335509.sh')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        (REPORT/'training_exit.json').write_text(json.dumps(dict(returncode=result.returncode))+'\n')
        (REPORT/'status.json').write_text(json.dumps(dict(stage='complete' if result.returncode==0 else 'training_failed'))+'\n')
        if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
