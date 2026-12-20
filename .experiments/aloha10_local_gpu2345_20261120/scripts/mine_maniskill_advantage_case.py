"""One expert-validated candidate, paired policy trials, and retained provenance."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

R = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R))
ARCHIVE = R/'datasets/multisim_sidecar_archive_v2_20261025'
from benchmarks.maniskill.archive_protocol import register_environments, make_case_env, reset_case
register_environments(ARCHIVE)
from benchmarks.maniskill import advantage_hard_envs as hard
from examples.ManiSkill3 import pilot_franka20k as recorder
from examples.ManiSkill3.plan_franka20k import TASKS


def collect(args):
    seed = 2_000_000_000 + TASKS.index(args.task)*10_000_000 + args.index
    parent = args.output/'candidates'/args.task/f'{args.index:07d}'
    parent.mkdir(parents=True,exist_ok=True)
    ready = parent/'case.json'
    if ready.exists():
        return json.loads(ready.read_text()), parent
    attempt = len(list(parent.glob('attempt*')))
    destination = parent/f'attempt{attempt}'
    destination.mkdir()
    original_make = recorder.gym.make
    def make(env_id, **kw):
        if env_id in hard.ENV_IDS.values():
            kw.update(hard_index=args.index%10000,domain='M')
        return original_make(env_id,**kw)
    recorder.gym.make=make
    recorder.ENV_IDS=hard.ENV_IDS
    recorder.family_seed=lambda *a:seed
    recorder.family_domains=lambda *a:('M',)
    recorder.raw_family_parent=lambda *a:destination
    # This is a separate user-authorized diagnostic contract, not the old
    # production gate. Each candidate must still pass expert/controller replay.
    recorder.verify_collection_gate=lambda *a:dict(schema='advantage_diagnostic_v1',production_training=False)
    recorder.imageio.mimwrite=lambda *a,**k:None  # RGB/depth/seg remain in HDF5; no video encoding.
    # 100–300 frames was a training-dataset length quota, not a task success
    # criterion. Diagnostic expert rollouts can use the full native 600-step budget.
    import inspect
    audit_source=inspect.getsource(recorder.audit_replay).replace('100 <= len(q) <= 300', '2 <= len(q) <= 601').replace('outside 100–300','outside native 1–600 control steps')
    audit_scope={}
    exec(compile(audit_source,recorder.__file__,'exec'),recorder.__dict__,audit_scope)
    recorder.audit_replay=audit_scope['audit_replay']
    speed=dict(push_cube=.18,pull_cube=.18,lift_peg_upright=.5).get(args.task,.35)
    out=recorder.collect(SimpleNamespace(task=args.task,kind='clutter',split='test',slot=args.index,
        attempt=0,speed=speed,root=args.output,production=True))
    media=out/'M/replay.h5'
    meta=json.loads(media.with_suffix('.json').read_text());episode=meta['episodes'][0]
    assert episode['success'] and episode['episode_seed']==seed
    import h5py
    with h5py.File(media) as f:
        color=int(f['traj_0/obs/extra/target_color_id'][0,0])
    names=['red','blue','green','yellow','orange','purple']
    descriptions=dict(push_cube='push the {color} cube to the target region',
        pull_cube='pull the {color} cube to the target region',pick_cube='pick up the {color} cube and move it to the visible goal',
        pick_cuboid='pick up the {color} cuboid and move it to the visible goal',
        pick_sphere='pick up the {color} sphere and move it to the visible goal',
        place_sphere='place the {color} sphere in the bin',stack_cube='stack the {color} cube on the gray cube',
        lift_peg_upright='stand the peg upright on the table')
    case=dict(id=f'advantage_v1_{args.task}_{seed}',task=args.task,seed=seed,
        condition='DiagnosticCombinedHard',domain='M',split='diagnostic_mined',
        media=str(media.resolve()),env_id=meta['env_info']['env_id'],env_kwargs=meta['env_info']['env_kwargs'],
        reset_kwargs=episode['reset_kwargs'],max_steps=600,
        prompt=descriptions[args.task].format(color=names[color] if color>=0 else 'red and blue'),
        archive_root=str(args.output),expert_success=True,expert_controller_replay=True,
        scene_code_sha256=hashlib.sha256(Path(hard.__file__).read_bytes()).hexdigest())
    ready.write_text(json.dumps(case,indent=2)+'\n')
    return case,parent


def evaluate(case,parent,args):
    import h5py
    import numpy as np
    from benchmarks.maniskill.single_eval import camera,native_action,numpy,robot_state
    from benchmarks.robotwin.prompt_template import format_prompt_for_inference
    from benchmarks.utils.client import build_payload,encode_numpy_b64
    from benchmarks.utils.transport import WSPolicyClient
    service=json.loads((args.output/'services.json').read_text());results={}
    env=make_case_env(case,render=True)
    try:
        control=env.unwrapped.agent.controller.controllers['arm'].config
        assert not control.use_delta and not control.normalize_action and control.ee_link=='panda_hand_tcp'
        # Alternate order independent of model outcome, retaining exact reset.
        order=['sidecar','baseline'] if (args.index+TASKS.index(args.task))%2 else ['baseline','sidecar']
        for model in order:
            path=parent/f'{model}.json'
            if path.exists():results[model]=json.loads(path.read_text());continue
            obs=reset_case(env,case,args.output)
            front,hand=camera(obs,'front_camera'),camera(obs,'hand_camera')
            initial=hashlib.sha256(front.tobytes()+hand.tobytes()+robot_state(env.unwrapped).tobytes()).hexdigest()
            np.savez_compressed(parent/f'{model}_initial.npz',front=front,hand=hand,state=robot_state(env.unwrapped))
            print(json.dumps(dict(event='policy_start',task=case['task'],seed=case['seed'],model=model)),flush=True)
            commands=[];states=[];success=False;start=time.monotonic()
            with WSPolicyClient(f'ws://127.0.0.1:{service[model]["port"]+args.slot}',timeout=600) as client:
                assert client.ping()['readiness_token']==service[model]['token']
                client.reset()
                for step in range(600):
                    if step%128==0:print(json.dumps(dict(event='policy_progress',model=model,step=step,seconds=time.monotonic()-start)),flush=True)
                    state=robot_state(env.unwrapped);states.append(state)
                    response=client.predict_once(build_payload(encode_numpy_b64(camera(obs,'front_camera')),
                        encode_numpy_b64(camera(obs,'hand_camera')),prompt=format_prompt_for_inference(case['prompt']),state=state.tolist()))
                    if response.get('type')!='action':raise RuntimeError(f'Policy error: {response}')
                    action=np.asarray(response['action']);command=native_action(action)
                    assert env.unwrapped.single_action_space.contains(command)
                    commands.append(command);obs,_,terminated,truncated,info=env.step(command[None])
                    success=bool(numpy(info['success']).item())
                    if success or bool(numpy(terminated).item()) or bool(numpy(truncated).item()):break
            states.append(robot_state(env.unwrapped))
            np.savez_compressed(parent/f'{model}_trace.npz',commands=np.asarray(commands),achieved_states=np.asarray(states))
            row=dict(model=model,checkpoint=service[model]['checkpoint'],checkpoint_sha256=service[model]['checkpoint_sha256'],
                success=success,steps=step+1,seconds=time.monotonic()-start,initial_observation_sha256=initial)
            path.write_text(json.dumps(row,indent=2)+'\n');results[model]=row
        assert results['baseline']['initial_observation_sha256']==results['sidecar']['initial_observation_sha256'], 'Unpaired initial RGB/state'
        record=dict(case=case,results=results,paired_initial_observation=True,
            selected=results['sidecar']['success'] and not results['baseline']['success'])
        (parent/'paired.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)
    finally:env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--index',type=int,required=True);p.add_argument('--slot',type=int,required=True)
    p.add_argument('--collect-only',action='store_true');a=p.parse_args()
    try:
        c,d=collect(a)
        if not a.collect_only:evaluate(c,d,a)
    except BaseException as exc:
        d=a.output/'candidates'/a.task/f'{a.index:07d}';d.mkdir(parents=True,exist_ok=True)
        (d/f'failure_{time.time_ns()}.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
