"""Use the existing debug allocation for two sequential initialization ablations."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
JOB = os.environ.get('OPENWAM_ABLATION_JOB_ID', '1336778')
REPORT = ROOT / f'outputs/maniskill_sidecar/three_task_init_ablation_job{JOB}'
STAGES = ('foundation_warmup1k', 'midtrain56892')


def run_pair():
    for stage in STAGES:
        command = ['srun', f'--jobid={JOB}', '-N1', '-n1', '-c24', '--gres=gpu:4',
                   '--immediate=60', '--unbuffered', 'bash',
                   str(ROOT / 'scripts/cluster/launch_maniskill_three_task_ablation.sh'), stage]
        (REPORT / 'status.json').write_text(json.dumps(dict(stage=stage, phase='training')) + '\n')
        with (REPORT / f'{stage}.log').open('a') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        finals = list((REPORT / stage / 'runs').glob('*/checkpoint_step_14272.safetensors'))
        assert len(finals) == 1 and finals[0].stat().st_size > 20_000_000_000, finals
        print('COMPLETED', stage, finals[0], flush=True)
    (REPORT / 'status.json').write_text(json.dumps(dict(phase='complete', stages=STAGES)) + '\n')


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / 'watcher.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # shortcut: detached login-node watcher needs restarting after a login-node reboot.
        while True:
            state = subprocess.check_output(['squeue', '-h', '-j', JOB, '-o', '%T'], text=True).strip()
            if state == 'RUNNING':
                break
            if state != 'PENDING':
                raise RuntimeError(f'Job {JOB} is not runnable: {state!r}')
            print('WAITING_FOR_ALLOCATION', JOB, flush=True)
            time.sleep(60)
        try:
            run_pair()
        except Exception as error:
            (REPORT / 'failure.json').write_text(json.dumps(dict(error=str(error))) + '\n')
            raise


if __name__ == '__main__':
    main()
