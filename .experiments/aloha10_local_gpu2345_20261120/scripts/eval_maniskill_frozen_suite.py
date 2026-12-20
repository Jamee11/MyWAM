"""Evaluate the currently selected, explicitly biased diagnostic suite with either model."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from benchmarks.maniskill.frozen_suite import load_suite
from benchmarks.maniskill.run_archive_eval import aggregate, rendering_errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', type=Path)
    p.add_argument('--subset', choices=('all', 'inserted70'), default='all')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--model-gpu', type=int, default=5)
    p.add_argument('--sim-gpus', default='1,3,4')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--port', type=int, default=23300)
    p.add_argument('--sim-python', default='/remote-home/jinminghao/miniconda3/envs/maniskill-eort-v1/bin/python')
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    if args.workers < 1:
        p.error('Positive worker count required')
    plan = load_suite(args.suite)
    validation_plan = dict(plan)
    if args.subset == 'inserted70':
        plan = dict(plan, cases=[c for c in plan['cases'] if c.get('outcome_selected')],
                    episodes=70, subset='inserted70')
        assert len(plan['cases']) == 70
    directory = Path(plan['archive_root'])
    assert json.loads((directory/'build_audit.json').read_text())['passed']
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    print(json.dumps(dict(suite=plan['suite_id'], dataset_role=plan['dataset_role'],
        not_unbiased_benchmark=True, episodes=plan['episodes'], subset=args.subset,
        inference=plan['inference']), indent=2), flush=True)
    if args.check_only:
        return
    from omegaconf import OmegaConf
    from benchmarks.maniskill.archive_eval import prepare
    from benchmarks.maniskill.serve_sidecar import archive_validation_inputs
    config = OmegaConf.load(args.checkpoint.parent/'config.yaml')
    sidecar = 'relational_sidecar' in config.model.architecture.variant
    out = args.output or R/'outputs/maniskill_eval'/('selected70_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f'Evaluation output: {out}', flush=True)
    (out/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    (out/'validation_plan.json').write_text(json.dumps(validation_plan, indent=2)+'\n')
    evaluation_plan_sha256 = hashlib.sha256((out/'plan.json').read_bytes()).hexdigest()
    prepare(SimpleNamespace(checkpoint=args.checkpoint, output=out/'deployment'))
    deploy = OmegaConf.load(out/'deployment/deploy.yaml')
    deploy.inference.inference_horizon = plan['inference']['execute_steps']
    deploy.inference.denoise_steps = plan['inference']['denoise_steps']
    OmegaConf.save(deploy, out/'deployment/deploy.yaml')
    projection = json.loads((out/'deployment/deployment_projection.json').read_text())
    projection.update(replan_every=32, compile='ffn' if sidecar else 'official joint MoT')
    (out/'deployment/deployment_projection.json').write_text(json.dumps(projection, indent=2)+'\n')
    if sidecar:
        (out/'serve.py').write_text('from benchmarks.maniskill.serve_sidecar import main\nmain()\n')
    else:
        shutil.copy2(directory/'environment/serve_baseline_template.py', out/'serve.py')
        (out/'fixtures.json').write_text(json.dumps(archive_validation_inputs(out/'validation_plan.json'))+'\n')
    h = hashlib.sha256()
    with args.checkpoint.open('rb') as f:
        for block in iter(lambda: f.read(16*1024**2), b''):
            h.update(block)
    (out/'checkpoint.sha256').write_text(h.hexdigest()+'\n')
    token = secrets.token_hex(16)
    base = dict(os.environ, PYTHONPATH=str(R), PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1',
        HF_ENDPOINT='https://hf-mirror.com', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        TORCH_WARM_POOL='0', OMP_NUM_THREADS='2', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    owned = []; active = []; completed = {}; batch = 0; counts = {}; reserved = {}
    # Interleave task/condition batches instead of draining one long task first.
    groups = {}
    for c in plan['cases']:
        groups.setdefault((c['task'], c['condition']), []).append(c)
    pending = []
    while any(groups.values()):
        for group in groups.values():
            pending.extend(group[:10]); del group[:10]
    def launch(command, path, env):
        with path.open('a') as log:
            child = subprocess.Popen(command, cwd=R, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        owned.append(child)
        return child
    def rows(path):
        records = []
        if path.exists():
            for line in path.read_text().splitlines():
                try: records.append(json.loads(line))
                except json.JSONDecodeError: pass
        return records
    def status(stage, **extra):
        current = list(completed.values())
        for job in active:
            if not rendering_errors(job['path']/'client.log'):
                current.extend(rows(job['path']/'run/episodes.jsonl'))
        assert len({r['id'] for r in current}) == len(current)
        record = dict(stage=stage, suite_id=plan['suite_id'], dataset_role='outcome_selected_diagnostic',
            not_unbiased_benchmark=True, subset=args.subset,
            frozen_plan_sha256=plan['frozen_plan_sha256'], evaluation_plan_sha256=evaluation_plan_sha256,
            episodes=plan['episodes'], completed_episodes=len(current),
            successes=sum(r['success'] for r in current), active_workers=len(active),
            utc=datetime.now(timezone.utc).isoformat(), **extra)
        temp = out/'status.tmp'; temp.write_text(json.dumps(record, indent=2)+'\n'); temp.replace(out/'status.json')
    model = None
    try:
        env = dict(base, CUDA_VISIBLE_DEVICES=str(args.model_gpu),
            OPENWAM_MANISKILL_EVAL_PLAN=str(out/'validation_plan.json'), TORCHINDUCTOR_CACHE_DIR=str(out/'inductor'))
        model = launch([sys.executable, '-u', str(out/'serve.py'), '--ckpt-dir', str(out/'deployment/checkpoint'),
            '--config', str(out/'deployment/deploy.yaml'), '--manifest', str(out/'server_manifest.json'),
            '--port', str(args.port), '--slots', str(args.workers), '--readiness-token', token], out/'server.log', env)
        status('loading_model', model_pid=model.pid)
        from benchmarks.utils.transport import WSPolicyClient
        while True:
            if model.poll() is not None:
                raise RuntimeError('Model exited; see server.log')
            try:
                with WSPolicyClient(f'ws://127.0.0.1:{args.port}', timeout=5) as client:
                    assert client.ping()['readiness_token'] == token
                break
            except (ConnectionError, OSError, TimeoutError):
                time.sleep(3)
        gpus = [int(g) for g in args.sim_gpus.split(',')]
        while pending or active:
            if model.poll() is not None:
                raise RuntimeError('Model exited during evaluation')
            for job in list(active):
                if not job['released'] and time.monotonic()-job['start'] > 90:
                    reserved[job['gpu']] -= 1024; job['released'] = True
                if job['child'].poll() is None:
                    continue
                found = [] if rendering_errors(job['path']/'client.log') else rows(job['path']/'run/episodes.jsonl')
                expected = {c['id']: c for c in job['cases']}
                for row in found:
                    assert row['id'] in expected and row['id'] not in completed
                    assert all(row[k] == expected[row['id']][k] for k in ('task','condition','split','domain','seed'))
                    completed[row['id']] = row
                todo = [c for c in job['cases'] if c['id'] not in completed]
                if any(counts[c['id']] >= 5 for c in todo):
                    raise RuntimeError('Incomplete cases failed five attempts; retain logs')
                pending[:0] = todo
                if not job['released']:
                    reserved[job['gpu']] -= 1024
                active.remove(job)
            if pending and len(active) < args.workers:
                raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'], text=True)
                free = {int(a):int(b) for a,b in [line.split(',') for line in raw.splitlines()]}
                choices = [g for g in gpus if free[g]-reserved.get(g,0) >= 1536]
                slots = [i for i in range(args.workers) if not any(j['slot'] == i for j in active)]
                if choices and slots:
                    gpu = max(choices, key=lambda g: free[g]-reserved.get(g,0)); slot = slots[0]
                    cases = pending[:10]; del pending[:10]; batch += 1
                    d = out/'workers'/f'batch{batch}'; d.mkdir(parents=True)
                    (d/'plan.json').write_text(json.dumps(dict(plan,cases=cases,episodes=len(cases))))
                    for c in cases:
                        counts[c['id']] = counts.get(c['id'],0)+1
                    sim_env = dict(base, CUDA_VISIBLE_DEVICES=str(gpu),
                        LD_PRELOAD=os.environ.get('MANISKILL_GPUCOMP_LIBRARY','/usr/lib/x86_64-linux-gnu/libnvidia-gpucomp.so.550.127.08'),
                        VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
                    child = launch([args.sim_python, str(R/'scripts/maniskill_frozen_rollout.py'), 'rollout',
                        '--plan', str(d/'plan.json'), '--output', str(d/'run'), '--port', str(args.port+slot),
                        '--readiness-token', token], d/'client.log', sim_env)
                    active.append(dict(child=child,path=d,cases=cases,gpu=gpu,slot=slot,
                        start=time.monotonic(),released=False)); reserved[gpu] = reserved.get(gpu,0)+1024
            status('running', model_pid=model.pid)
            time.sleep(2)
        summary = aggregate(plan, list(completed.values()))
        summary.update(suite_id=plan['suite_id'], dataset_role=plan['dataset_role'],
            not_unbiased_benchmark=True, result_origin='fresh_rollouts', checkpoint_sha256=h.hexdigest(),
            frozen_plan_sha256=plan['frozen_plan_sha256'], subset=args.subset,
            evaluation_plan_sha256=evaluation_plan_sha256)
        (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        status('complete', model_pid=model.pid)
    except BaseException as exc:
        status('failed', error=repr(exc)); raise
    finally:
        for child in owned:
            if child.poll() is None: child.terminate()
        for child in owned:
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired: child.kill(); child.wait()


if __name__ == '__main__':
    main()
