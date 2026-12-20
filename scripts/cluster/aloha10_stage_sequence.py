"""Sequential, isolated five-epoch ablations inside already allocated four GPUs."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
PLANS={'1339462':('full','shallow','middle'),'1336778':('baseline','deep')}


def validate_run(root,variant,updates=2995,expected_stages=None,final_epoch=4):
    from omegaconf import OmegaConf
    runs=list((root/variant/'runs').glob(f'*/checkpoint_step_{updates}.safetensors'))
    assert len(runs)==1,runs
    weight=runs[0]
    with weight.open('rb') as f:n=int.from_bytes(f.read(8),'little');assert 0<n<32*1024*1024;header=json.loads(f.read(n))
    tensors={k:v for k,v in header.items() if k!='__metadata__'}
    assert weight.stat().st_size==n+8+max(v['data_offsets'][1] for v in tensors.values())
    config=OmegaConf.load(weight.parent/'config.yaml')
    assert config.training.num_epochs==5 and not config.training.save_full_states_for_resume
    stage_ids={int(k.split('.')[2]) for k in tensors if k.startswith('sidecar.stages.')}
    if expected_stages is None:
        expected_stages={'full':{0,1,2},'baseline':set()}.get(variant,{0})
    assert stage_ids==expected_stages,stage_ids
    assert (weight.parent/'normalization_stats.npy').is_file() and (weight.parent/'tokenizer').is_dir()
    for rank in range(4):
        p=weight.parent/f'metrics_rank{rank}.jsonl'
        with p.open('rb') as f:f.seek(max(0,p.stat().st_size-7000));last=json.loads(f.read().splitlines()[-1])
        assert (last['micro_step'],last['optimizer_step'],last['epoch'])==(updates*2,updates,final_epoch),last
    return dict(weight=str(weight),bytes=weight.stat().st_size,optimizer_updates=updates,microsteps=updates*2,epochs=5)


def main():
    job=os.environ['SLURM_JOB_ID'];variants=PLANS[job]
    report=ROOT/f'outputs/aloha10_stage_depth/job{job}';report.mkdir(parents=True,exist_ok=True)
    with (report/'sequence.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (report/'exit.json').exists(),'Inspect completed/failed sequence before relaunch'
        try:
            for variant in variants:
                (report/'status.json').write_text(json.dumps(dict(phase='training',variant=variant,plan=variants,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
                with (report/f'{variant}.log').open('a') as log:
                    command=['bash',str(ROOT/'scripts/cluster/launch_aloha10_stage_ablation.sh'),variant]
                    subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                proof=validate_run(report,variant)
                (report/f'{variant}_complete.json').write_text(json.dumps(proof,indent=2)+'\n')
                print('ALOHA10_VARIANT_COMPLETE',variant,json.dumps(proof),flush=True)
            (report/'status.json').write_text(json.dumps(dict(phase='complete',plan=variants))+'\n')
            (report/'exit.json').write_text('{"returncode":0}\n')
        except Exception as error:
            (report/'status.json').write_text(json.dumps(dict(phase='failed',error=str(error)))+'\n')
            (report/'exit.json').write_text('{"returncode":1}\n')
            raise


if __name__=='__main__':main()
