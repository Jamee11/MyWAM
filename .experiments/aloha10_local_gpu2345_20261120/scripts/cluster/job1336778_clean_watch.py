"""Launch the editable default command when the existing four-GPU allocation starts."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
JOB=os.environ.get('OPENWAM_DEFAULT_JOB_ID','1336778')
REPORT=Path(os.environ.get('OPENWAM_DEFAULT_REPORT',str(ROOT/f'outputs/maniskill_clean_pair/job{JOB}')))
COMMAND=Path(os.environ.get('OPENWAM_DEFAULT_COMMAND',str(ROOT/'scripts/cluster/job1336778_command.sh')))


def run_default():
    command=['srun',f'--jobid={JOB}','-N1','-n1','-c24','--gres=gpu:4',
             '--immediate=60','--unbuffered','bash',str(COMMAND)]
    (REPORT/'default_status.json').write_text(json.dumps(dict(phase='training',command=command))+'\n')
    with (REPORT/'default_train.log').open('a') as log:
        result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    (REPORT/'default_exit.json').write_text(json.dumps(dict(returncode=result.returncode))+'\n')
    (REPORT/'default_status.json').write_text(json.dumps(dict(phase='idle_allocation_retained',returncode=result.returncode))+'\n')
    print('DEFAULT_COMMAND_ENDED',result.returncode,'allocation retained by original sleep batch',flush=True)


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/'default_watcher.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (REPORT/'default_exit.json').exists():raise RuntimeError('Default command already ended; inspect before relaunching')
        # shortcut: restart this login-node watcher after a login-node reboot.
        while True:
            state=subprocess.check_output(['squeue','-h','-j',JOB,'-o','%T'],text=True).strip()
            if state=='RUNNING':break
            if state!='PENDING':raise RuntimeError(f'Allocation state is {state!r}')
            (REPORT/'default_status.json').write_text(json.dumps(dict(phase='waiting_for_allocation'))+'\n')
            print('WAITING_FOR_ALLOCATION',JOB,flush=True);time.sleep(30)
        run_default()


if __name__=='__main__':main()
