"""Warm checkpoint files on CPU; retry pre-update OOM on four idle A100s."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def select_gpus(output):
    eligible = []
    for line in output.splitlines():
        index, name, total, free, utilization = [s.strip() for s in line.split(',')]
        if 'A100' in name and int(total) >= 75000 and int(free) >= 76000 and int(utilization) <= 10:
            eligible.append(int(index))
    return sorted(eligible)[:4] if len(eligible) >= 4 else []


def gpu_snapshot():
    return subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,name,memory.total,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits',
    ], text=True, timeout=20)


def retryable_oom(attempt):
    log = attempt/'train.log'
    if not log.exists() or 'out of memory' not in log.read_text(errors='replace').lower():
        return False
    for path in attempt.glob('runs/*/metrics_rank*.jsonl'):
        for line in path.read_text().splitlines():
            if json.loads(line)['optimizer_step'] > 0:
                return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    out = args.spec.resolve().parent
    if (out/'launch.json').exists():
        raise RuntimeError('This experiment was already launched; inspect its status before resuming')

    def report(status, **kwargs):
        save(out/'status.json', dict(status=status, supervisor_pid=os.getpid(),
             utc=datetime.now(timezone.utc).isoformat(), **kwargs))

    report('cpu_checkpoint_warming')
    # Fault the full file into the host page cache, without creating a CUDA context.
    digest = hashlib.sha256()
    with Path(spec['checkpoint']).open('rb') as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            digest.update(chunk)
    save(out/'cpu_ready.json', dict(checkpoint=spec['checkpoint'], sha256=digest.hexdigest(),
         scope='checkpoint integrity digest and host page-cache warming; per-rank model construction happens after GPU selection',
         utc=datetime.now(timezone.utc).isoformat()))
    previous = []
    attempt_number = 0
    while True:
        snapshot = gpu_snapshot()
        selected = select_gpus(snapshot)
        report('waiting_for_four_idle_gpus', eligible=selected, snapshot=snapshot)
        if selected and selected == previous:
            attempt_number += 1
            attempt = out/'attempts'/f'{attempt_number:03d}'
            (attempt/'config').mkdir(parents=True, exist_ok=False)
            config = (out/'config/config.yaml').read_text().replace(str(out/'runs'), str(attempt/'runs'))
            (attempt/'config/config.yaml').write_text(config)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(map(str, selected)),
                       PIPER_DIRECT_START='1', HF_ENDPOINT='https://hf-mirror.com',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled',
                       HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4',
                       OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
                       PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TORCH_WARM_POOL='0')
            for key in ['EA_HANDOVER_DIR', 'EA_GAS_CHECK_DIR', 'EA_PREDECESSOR_DONE_FILE',
                        'EA_STOP_AFTER_OPT_STEPS', 'PYTHONHOME', 'PYTHONPATH', 'CHECK_ONLY']:
                env.pop(key, None)
            report('checking_four_gpu_gradient_mean', gpus=selected)
            with (attempt/'gradient_probe.log').open('x') as log:
                result = subprocess.run([spec['python'], 'scripts/cluster/check_grad_accumulation.py',
                                         str(attempt/'gradient_check')], cwd=ROOT, env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                if 'out of memory' in (attempt/'gradient_probe.log').read_text(errors='replace').lower():
                    report('waiting_after_probe_oom', gpus=selected, attempt=str(attempt))
                    previous = []
                    time.sleep(60)
                    continue
                report('failed_gradient_probe', returncode=result.returncode, gpus=selected)
                raise RuntimeError('Four-GPU gradient probe failed; formal training not launched')
            if not set(selected).issubset(select_gpus(gpu_snapshot())):
                previous = []
                continue
            command = [spec['python'], '-m', 'torch.distributed.run', '--standalone',
                       '--local-addr=127.0.0.1', '--nnodes=1', '--nproc_per_node=4',
                       'scripts/train_piper_archive_patchwam.py',
                       '--config-path='+str(attempt/'config'), '--config-name=config']
            with (attempt/'train.log').open('x') as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            save(out/'launch.json', dict(pid=child.pid, command=command, gpus=selected,
                 utc=datetime.now(timezone.utc).isoformat()))
            report('training_process_started', training_pid=child.pid, gpus=selected, attempt=str(attempt))
            code = child.wait()
            if code and retryable_oom(attempt):
                (out/'launch.json').rename(attempt/'launch.json')
                report('waiting_after_preupdate_oom', returncode=code, gpus=selected, attempt=str(attempt))
                previous = []
                time.sleep(60)
                continue
            report('complete' if code == 0 else 'failed', returncode=code, gpus=selected)
            return
        previous = selected
        time.sleep(10)


if __name__ == '__main__':
    main()
