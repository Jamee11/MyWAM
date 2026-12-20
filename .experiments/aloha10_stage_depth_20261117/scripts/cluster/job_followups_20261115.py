"""Two explicit followups inside existing Slurm allocations; no sbatch or GPU reservation."""
import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT/'.experiments/a100_wam_speed_20261115'
OLD_RUN = ROOT/'outputs/maniskill_sidecar/pull_push_midtrain_1epoch_job1335509/runs/2026-11-14_01-49-57'
PAIR = ROOT/'outputs/maniskill_sidecar/three_task_init_ablation_job1334951'
SIDE_RUN = PAIR/'midtrain56892/runs/2026-11-15_05-29-30'
REPORT = ROOT/'outputs/a100_wam_speed_job1334951'
BENCH_JOB = '1334951'
SIDE_WEIGHT = 'checkpoint_step_14272.safetensors'


def configure_benchmark(job):
    global REPORT, SIDE_RUN, SIDE_WEIGHT, BENCH_JOB
    BENCH_JOB = job
    REPORT = ROOT/f'outputs/a100_wam_speed_job{job}'
    SIDE_RUN = OLD_RUN if job == '1331386' else PAIR/'midtrain56892/runs/2026-11-15_05-29-30'
    SIDE_WEIGHT = 'checkpoint_step_5168.safetensors' if job == '1331386' else 'checkpoint_step_14272.safetensors'


def ready(job):
    if job == '1331386':
        marker = ROOT.parent/'openpi/setup_reports/job1331386_maniskill_after_piper_20261113/exit.json'
        if not marker.exists():return False
        if json.loads(marker.read_text())['returncode'] != 0:raise RuntimeError('Pi05 failed; do not start resume automatically')
        final = ROOT.parent/'openpi/checkpoints/finetune/pi05_openwam_maniskill/maniskill_2epoch_job1331386_effective256/20869/_CHECKPOINT_METADATA'
        if not final.exists():raise RuntimeError('Pi05 success marker exists but final20869 is missing')
        return True
    marker = PAIR/'status.json'
    if not marker.exists() or json.loads(marker.read_text()).get('phase') != 'complete':return False
    return (SIDE_RUN/'checkpoint_step_14272.safetensors').stat().st_size == 24862363126


def srun(job, command):
    return ['srun',f'--jobid={job}','-N1','-n1','-c24','--gres=gpu:4','--immediate=60','--unbuffered']+command


def grid():
    return [(mode,strategy) for mode in ('foundation','sidecar_off','full_sidecar')
            for strategy in (('eager','ffn','sidecar','full_default','full_autotune') if mode=='full_sidecar'
                             else ('eager','native','full_default','full_autotune'))]


def benchmark_seconds(end_time, max_seconds=80*60):
    return max(0,min(max_seconds,datetime.datetime.fromisoformat(end_time).timestamp()-time.time()-300))


def summarize(trials):
    summary={}
    for mode in ('foundation','sidecar_off','full_sidecar'):
        rows=[v for v in trials if v['model_mode']==mode]
        same=[v for v in rows if v['denoise_steps']==10 and v['compile_equivalence_passed']]
        groups=dict(uncached10=[v for v in same if not v['velocity_cache']],
                    default_cache10=[v for v in same if v['velocity_cache'] and v['cache_threshold']==.99 and v['max_skips']==3],
                    any_cache10=[v for v in same if v['velocity_cache']],
                    fastest_any_budget=[v for v in rows if v['compile_equivalence_passed'] is not False])
        summary[mode]={name:min(values,key=lambda v:v['median_seconds']) for name,values in groups.items() if values}
    return summary


def stage_foundation():
    import shutil
    from omegaconf import OmegaConf
    source=ROOT.parents[1]/'ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model'
    target=REPORT/'foundation'
    target.mkdir(parents=True,exist_ok=True)
    cfg=OmegaConf.load(source/'config.yaml')
    # The official weights/model stay intact; both modes use the same ManiSkill input packing and units.
    cfg.dataloader=OmegaConf.load(SIDE_RUN/'config.yaml').dataloader
    OmegaConf.save(cfg,target/'config.yaml')
    weight=target/'checkpoint_step_154000.safetensors'
    if not weight.exists():os.link(source/weight.name,weight)
    shutil.copy2(SIDE_RUN/'normalization_stats.npy',target/'normalization_stats.npy')
    shutil.copytree(source/'tokenizer',target/'tokenizer',dirs_exist_ok=True)
    return target


def benchmark(*, warm_samples=20, worker_timeout_seconds=20*60, max_seconds=80*60):
    REPORT.mkdir(parents=True,exist_ok=True)
    foundation=stage_foundation()
    weights=[]
    for p in (foundation/'checkpoint_step_154000.safetensors', SIDE_RUN/SIDE_WEIGHT):
        digest=hashlib.sha256()
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(16*1024*1024),b''):digest.update(block)
        weights.append(dict(path=str(p),bytes=p.stat().st_size,sha256=digest.hexdigest()))
    (REPORT/'weights_manifest.json').write_text(json.dumps(weights,indent=2)+'\n')
    visible=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(visible)==4
    hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,driver_version','--format=csv'],text=True)
    (REPORT/'hardware.txt').write_text(hardware)
    tasks=grid();active={};exits={};started={}
    (REPORT/'workers').mkdir(exist_ok=True)
    end=subprocess.check_output(['squeue','-h','-j',BENCH_JOB,'-o','%e'],text=True).strip()
    budget=benchmark_seconds(end, max_seconds)
    deadline=time.monotonic()+budget
    while (tasks or active) and time.monotonic()<deadline:
        for gpu in range(4):
            if gpu in active or not tasks:continue
            # Only one CPU model constructor at a time; loaded workers run concurrently on all four GPUs.
            if any(not (directory/'model_loaded.json').exists() for _,_,directory in active.values()):break
            mode,strategy=tasks.pop(0);name=f'{mode}__{strategy}';directory=REPORT/'workers'/name
            directory.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=visible[gpu],PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',
                     OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',HF_HUB_OFFLINE='1',
                     TRANSFORMERS_OFFLINE='1',HF_ENDPOINT='https://hf-mirror.com',
                     TORCH_EXTENSIONS_DIR=str(CODE/'.cache/torch_extensions'),
                     TORCHINDUCTOR_CACHE_DIR=str(CODE/'.cache'/name))
            env.pop('PYTHONPATH',None)
            command=[str(ROOT/'.venv/bin/python'),str(CODE/'scripts/benchmark_sidecar_a100.py'),
                     '--checkpoint',str(foundation if mode=='foundation' else SIDE_RUN),
                     '--manifest',str(ROOT/'datasets/maniskill_train16k_rgb_only_20261107/manifest.pull_push_train_20261113.json'),
                     '--output',str(directory),'--strategy',strategy,'--model-mode',mode,'--warm-samples',str(warm_samples)]
            with (directory/'worker.log').open('a') as log:
                p=subprocess.Popen(command,cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            active[gpu]=(name,p,directory);started[name]=time.monotonic()
        for gpu,(name,p,directory) in list(active.items()):
            if p.poll() is None and time.monotonic()-started[name]>worker_timeout_seconds:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            if p.poll() is not None:exits[name]=p.returncode;del active[gpu]
        time.sleep(3)
    for name,p,directory in active.values():
        if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(timeout=20)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        exits[name]=p.returncode
    trials=[]
    for directory in sorted((REPORT/'workers').iterdir()):
        p=directory/'result.json'
        if not p.exists():p=directory/'progress.json'
        if p.exists():
            d=json.loads(p.read_text())
            trials.extend(dict(model_mode=d['model_mode'],strategy=d['strategy'],**v) for v in d['variants'])
    result=dict(worker_returncodes=exits,unstarted=tasks,measured_trials=len(trials),trials=trials,best=summarize(trials),worker_budget_seconds=budget,allocation_job=BENCH_JOB,sidecar_weight_filename=SIDE_WEIGHT,warm_samples=warm_samples,worker_timeout_seconds=worker_timeout_seconds,
                timing='single A100, BF16, batch1, 32-action chunk; four GPUs search independently',
                closed_loop_quality_measured=False,checkpoint=str(SIDE_RUN),foundation_input_normalization='same ManiSkill stats as Sidecar, official Foundation weights unchanged')
    (REPORT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    columns=['model_mode','strategy','denoise_steps','velocity_cache','cache_threshold','max_skips','prompt_cache','median_seconds','p95_seconds','min_seconds','chunks_per_second','action_positions_per_second','max_action_deviation_from_eager10','compile_equivalence_passed','peak_allocated_bytes']
    with (REPORT/'summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(trials)
    lines=['# A100 WAM inference benchmark','',result['timing'],'',
           '10-step no-cache, default cache(.99/3), aggressive cache and fewer denoise steps are separate comparisons. Cache is approximate; fewer steps have unverified quality. 32/latency is chunk-amortized action throughput, not closed-loop feedback Hz. Cold timing excludes model construction and may include compilation. Compilation checks compare each setting to its own eager reference; failures remain in raw results.','',
           'Foundation uses the original official154000 weights/model with shared ManiSkill fixture normalization. Sidecar-Off is the finetuned model with zero Sidecar read/write calls and unused Sidecar parameters on CPU; it is not a separately trained baseline. Full mode retains Guide and all taps.','',
           '## Best measured medians','']
    for mode,groups in result['best'].items():
        for label,row in groups.items():lines.append(f"- {mode}/{label}: {row['median_seconds']:.6f}s/chunk, min={row['min_seconds']:.6f}s, p95={row['p95_seconds']:.6f}s; {row['strategy']}, steps={row['denoise_steps']}, cache={row['velocity_cache']} threshold={row['cache_threshold']}, max_skips={row['max_skips']}")
    (REPORT/'README_RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('BENCHMARK_FINISHED',len(trials),json.dumps(result['best']),flush=True)


def export_results():
    import shutil
    if (REPORT/'watcher.log').exists():shutil.copy2(REPORT/'watcher.log',REPORT/'watcher_snapshot.log')
    rows=[]
    for p in sorted(REPORT.rglob('*')):
        if not p.is_file() or 'foundation' in p.relative_to(REPORT).parts or p.name in ('export_inventory.json','watcher.lock','watcher.pid','watcher.log'):continue
        if p.suffix not in ('.json','.csv','.md','.log','.txt'):continue
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append(dict(source=str(p),relative=str(p.relative_to(REPORT)),bytes=p.stat().st_size,sha256=digest))
    (REPORT/'export_inventory.json').write_text(json.dumps(dict(job_id=BENCH_JOB,files=rows),indent=2)+'\n')


def main(job):
    out=ROOT/'outputs'/('pull_push_resume_job1331386' if job=='1331386' else 'a100_wam_speed_job1334951')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'watcher.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            state=subprocess.check_output(['squeue','-h','-j',job,'-o','%T'],text=True).strip()
            if state!='RUNNING':raise RuntimeError(f'Allocation {job} is not running: {state}')
            if ready(job):break
            print('WAITING_FOR_PREVIOUS_TRAINING',job,datetime.datetime.now().isoformat(),flush=True);time.sleep(30)
        if (out/'exit.json').exists():raise RuntimeError('Followup already has an exit record; inspect before restarting')
        command=['bash',str(ROOT/'scripts/cluster/launch_pull_push_resume_job1331386.sh')] if job=='1331386' else [str(ROOT/'.venv/bin/python'),str(Path(__file__).resolve()),'--job',job,'--benchmark-worker']
        (out/'status.json').write_text(json.dumps(dict(phase='running',command=command))+'\n')
        with (out/'srun.log').open('a') as log:
            result=subprocess.run(srun(job,command),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        (out/'exit.json').write_text(json.dumps(dict(returncode=result.returncode))+'\n')
        if job=='1331386' and result.returncode==0:
            final=OLD_RUN/'checkpoint_step_5168.safetensors'
            assert final.stat().st_size==24862363126
            with (OLD_RUN/'metrics_rank0.jsonl').open('rb') as stream:
                stream.seek(max(0,(OLD_RUN/'metrics_rank0.jsonl').stat().st_size-5000));last=json.loads(stream.read().splitlines()[-1])
            assert (last['micro_step'],last['optimizer_step'])==(5168,2584)
        (out/'status.json').write_text(json.dumps(dict(phase='complete' if result.returncode==0 else 'failed',returncode=result.returncode))+'\n')
        if job=='1334951':export_results()
        if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',choices=['1331386','1334951'],required=True)
    parser.add_argument('--benchmark-worker',action='store_true')
    args=parser.parse_args()
    if args.benchmark_worker:
        configure_benchmark(args.job)
        benchmark()
    else:main(args.job)
