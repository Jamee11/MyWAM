"""Deploy two frozen policies and mine 10 paired diagnostic advantages per task."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from datetime import datetime,timezone

R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R))
SIM='/remote-home/jinminghao/miniconda3/envs/maniskill-eort-v1/bin/python'
MODEL=str(R/'.venv/bin/python')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    O=args.output.resolve();config=json.loads((O/'experiment.json').read_text());tasks=config['tasks']
    base=dict(os.environ,PYTHONPATH=str(R),PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',
        HF_ENDPOINT='https://hf-mirror.com',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        TORCH_WARM_POOL='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    owned=[];models={};active={};attempts={};selected={};status={}
    def save(stage):
        status.update(stage=stage,utc=datetime.now(timezone.utc).isoformat(),
            selected_per_task={t:len(selected.get(t,[])) for t in tasks},selected_total=sum(map(len,selected.values())),
            target=80,active_workers=len(active),model_pids={k:v.pid for k,v in models.items()})
        tmp=O/'status.tmp';tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(O/'status.json')
    def launch(cmd,log,env):
        with log.open('a') as f:
            child=subprocess.Popen(cmd,cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        owned.append(child);return child
    def scan():
        selected.clear();counts={};success={k:0 for k in ['baseline','sidecar']};paired=[];rejected=0
        for task in tasks:
            rows=[]
            for folder in sorted((O/'candidates'/task).glob('*')) if (O/'candidates'/task).exists() else []:
                if (folder/'paired.json').exists():
                    row=json.loads((folder/'paired.json').read_text());paired.append(row)
                    for model in success:success[model]+=int(row['results'][model]['success'])
                    if row['selected'] and len(rows)<10:rows.append(row)
                elif (folder/'REJECTED.json').exists():rejected+=1
            selected[task]=rows;counts[task]=len(rows)
        out=dict(schema=config['schema'],selection=config['selection'],not_unbiased_benchmark=True,
            target=80,selected=sum(counts.values()),per_task=counts,cases=[r for t in tasks for r in selected[t]])
        (O/'selected/manifest.json').write_text(json.dumps(out,indent=2)+'\n')
        (O/'all_paired_results.json').write_text(json.dumps(paired,indent=2)+'\n')
        status.update(paired_candidates=len(paired),expert_or_infrastructure_rejected=rejected,
            successes_on_all_paired_candidates=success)
    try:
        scan();services={}
        for model,gpu,port in [('baseline',5,23200),('sidecar',6,23240)]:
            d=O/'runtime'/model;cfg=json.loads((d/'plan.json').read_text())
            ckpt=next((d/'deployment/checkpoint').glob('checkpoint_step_*.safetensors')).resolve()
            token=secrets.token_hex(16);services[model]=dict(port=port,token=token,checkpoint=str(ckpt),
                checkpoint_sha256=(d/'checkpoint.sha256').read_text().strip())
            env=dict(base,CUDA_VISIBLE_DEVICES=str(gpu),OPENWAM_MANISKILL_EVAL_PLAN=str(d/'plan.json'),
                TORCHINDUCTOR_CACHE_DIR=str(d/'inductor'))
            models[model]=launch([MODEL,'-u',str(d/'serve.py'),'--ckpt-dir',str(d/'deployment/checkpoint'),
                '--config',str(d/'deployment/deploy.yaml'),'--manifest',str(d/'server_manifest.json'),
                '--port',str(port),'--slots','16','--readiness-token',token],d/'server.log',env)
        (O/'services.json').write_text(json.dumps(services,indent=2)+'\n');save('loading_two_models')
        from benchmarks.utils.transport import WSPolicyClient
        for model in models:
            while True:
                if any(c.poll() is not None for c in models.values()):raise RuntimeError('Model exited during deployment; inspect runtime logs')
                try:
                    with WSPolicyClient(f'ws://127.0.0.1:{services[model]["port"]}',timeout=5) as client:
                        assert client.ping()['readiness_token']==services[model]['token']
                    break
                except (ConnectionError,OSError,TimeoutError):time.sleep(3)
        save('paired_collection_running')
        while sum(map(len,selected.values()))<80:
            if (O/'STOP').exists():save('stopped_by_request');return
            if any(c.poll() is not None for c in models.values()):raise RuntimeError('Model exited during mining')
            for task,j in list(active.items()):
                child=j['child']
                if child.poll() is None:continue
                del active[task];folder=j['folder']
                if child.returncode==0:
                    assert (folder/'paired.json').exists();scan()
                else:
                    log=j['log'].read_text(errors='replace')
                    infrastructure=any(s in log for s in ['CUDA out of memory','VK_ERROR','ErrorDeviceLost','ConnectionClosed','ConnectionRefused','TimeoutError'])
                    expected=any(s in log for s in ['Expert planning failure','terminal state','controller replay failed',
                        'Observed frame count','Clutter not observable','No collision-free clutter placement'])
                    if not infrastructure and not expected:
                        raise RuntimeError(f'Unexpected candidate failure; retained {j["log"]}')
                    key=(task,j['index']);attempts[key]=attempts.get(key,0)+1
                    if not infrastructure or attempts[key]>=3:
                        (folder/'REJECTED.json').write_text(json.dumps(dict(returncode=child.returncode,
                            infrastructure=infrastructure,log=str(j['log']),reason=log[-3000:]))+'\n')
                    # An incomplete candidate is retried before sampling a new seed.
            scan()
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
            free={int(a):int(b) for a,b in [line.split(',') for line in raw.splitlines()]}
            for slot,task in enumerate(tasks):
                if len(selected[task])>=10 or task in active:continue
                choices=[g for g in config['sim_gpus'] if free[g]>=2048 and sum(j['gpu']==g for j in active.values())<3]
                if not choices:continue
                gpu=max(choices,key=lambda g:free[g]-2048*sum(j['gpu']==g for j in active.values()))
                index=0
                while True:
                    folder=O/'candidates'/task/f'{index:07d}'
                    if not (folder/'paired.json').exists() and not (folder/'REJECTED.json').exists():break
                    index+=1
                folder.mkdir(parents=True,exist_ok=True);log=folder/f'worker_{time.time_ns()}.log'
                env=dict(base,CUDA_VISIBLE_DEVICES=str(gpu),
                    LD_PRELOAD='/usr/lib/x86_64-linux-gnu/libnvidia-gpucomp.so.550.127.08',
                    VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
                child=launch([SIM,'-u',str(R/'scripts/mine_maniskill_advantage_case.py'),'--output',str(O),
                    '--task',task,'--index',str(index),'--slot',str(slot)],log,env)
                active[task]=dict(child=child,gpu=gpu,folder=folder,index=index,log=log);free[gpu]-=2048
            save('paired_collection_running');time.sleep(5)
        save('complete_80_advantage_cases')
    except BaseException as exc:
        status['error']=repr(exc);save('failed');raise
    finally:
        for child in owned:
            if child.poll() is None:child.terminate()
        for child in owned:
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()


if __name__=='__main__':main()
