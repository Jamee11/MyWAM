"""Release1334951 only after its completed final; benchmark after1331386's resumed training."""
import argparse
import datetime
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
PAIR_RUN=ROOT/'outputs/maniskill_sidecar/three_task_init_ablation_job1334951/midtrain56892/runs/2026-11-15_05-29-30'
PULL_RUN=ROOT/'outputs/maniskill_sidecar/pull_push_midtrain_1epoch_job1335509/runs/2026-11-14_01-49-57'


def validate_final(run,micro,updates):
    weight=run/f'checkpoint_step_{micro}.safetensors'
    assert weight.stat().st_size==24862363126
    with weight.open('rb') as f:
        n=int.from_bytes(f.read(8),'little');assert 0<n<32*1024*1024;h=json.loads(f.read(n))
    assert n+8+max(v['data_offsets'][1] for k,v in h.items() if k!='__metadata__')==weight.stat().st_size
    for rank in range(4):
        p=run/f'metrics_rank{rank}.jsonl'
        with p.open('rb') as f:f.seek(max(0,p.stat().st_size-5000));d=json.loads(f.read().splitlines()[-1])
        assert(d['micro_step'],d['optimizer_step'])==(micro,updates),d
    return dict(weight=str(weight),bytes=weight.stat().st_size,micro_step=micro,optimizer_updates=updates,all_four_ranks_complete=True)


def dependency(mode):
    if mode=='release1334951':
        p=ROOT/'outputs/maniskill_sidecar/three_task_init_ablation_job1334951/status.json'
        if not p.exists() or json.loads(p.read_text()).get('phase')!='complete':return None
        return validate_final(PAIR_RUN,14272,7136)
    out=ROOT/'outputs/pull_push_resume_job1331386'
    p=out/'status.json'
    if not p.exists() or json.loads(p.read_text()).get('phase')!='complete':return None
    assert json.loads((out/'exit.json').read_text())['returncode']==0
    return validate_final(PULL_RUN,5168,2584)


def release_after_verified(proof,out):
    (out/'final_verified_before_release.json').write_text(json.dumps(proof,indent=2)+'\n')
    subprocess.run(['scancel','1334951'],check=True)
    (out/'released.json').write_text(json.dumps(dict(job_id='1334951',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_complete=True))+'\n')
    print('RELEASED_COMPLETED_ALLOCATION_1334951',flush=True)


def main(mode):
    out=ROOT/'outputs'/('release_job1334951_after_final' if mode=='release1334951' else 'a100_wam_speed_job1331386')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'redirect_watcher.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            proof=dependency(mode)
            if proof:break
            job='1334951' if mode=='release1334951' else '1331386'
            state=subprocess.check_output(['squeue','-h','-j',job,'-o','%T'],text=True).strip()
            if state!='RUNNING':raise RuntimeError(f'{job} ended before final verification: {state}')
            print('WAITING_FOR_COMPLETE_FINAL',mode,datetime.datetime.now().isoformat(),flush=True)
            time.sleep(10)
        if mode=='release1334951':release_after_verified(proof,out);return
        spec=importlib.util.spec_from_file_location('speed',ROOT/'scripts/cluster/job_followups_20261115.py')
        speed=importlib.util.module_from_spec(spec);spec.loader.exec_module(speed)
        speed.configure_benchmark('1331386')
        (out/'training_final_verified.json').write_text(json.dumps(proof,indent=2)+'\n')
        (out/'status.json').write_text(json.dumps(dict(phase='running',allocation_job='1331386'))+'\n')
        with (out/'srun.log').open('a') as log:
            result=subprocess.run(speed.srun('1331386',[str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/cluster/job_followups_20261115.py'),'--job','1331386','--benchmark-worker']),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        (out/'status.json').write_text(json.dumps(dict(phase='complete' if result.returncode==0 else 'failed',returncode=result.returncode))+'\n')
        speed.export_results()
        print('BENCHMARK_ON_1331386_FINISHED',result.returncode,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['release1334951','benchmark1331386'])
    main(p.parse_args().mode)
