"""OpenWAM EEF20 client with Kai0-style rolling joint trajectory fusion.

Only --execute writes motor targets. Never enables/disables/resets motors.
The original full32 client remains available as a separate baseline.
"""
import json,time,sys,traceback,multiprocessing
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import numpy as np
from agilex_inference_openwam_smooth import parser,model_state_from_feedback,plan_in_process
from agilex_inference_openwam import Policy
from agilex_inference_openwam_bounded import matrix,json_scalar
from kinematic_frames import KinematicFrames
from feedback_snapshot import snapshot,coherent_sample,validate_health
from rolling_trajectory import SmoothPathClock,fuse_trajectories

SIDES=('left','right')


def main():
    p=parser()
    p.description=__doc__
    p.set_defaults(action_hz=5.,speed_percent=15,pose_tolerance_mm=10.,pose_tolerance_deg=10.)
    p.add_argument('--mode',choices=['rolling','full_chunk'],default='rolling')
    p.add_argument('--blend_seconds',type=float,default=1.5)
    p.add_argument('--tracking_smooth_seconds',type=float,default=.30)
    a=p.parse_args()
    if sum(bool(x) for x in (a.execute,a.shadow,a.replay))!=1:p.error('Select exactly one of --execute, --shadow, --replay')
    if a.chunks<1 or a.control_hz<a.action_hz or min(a.action_hz,a.inference_rate,a.blend_seconds,a.tracking_smooth_seconds)<=0:p.error('Positive rates/windows and finite chunks required; control_hz >= action_hz')
    if not 1<=a.speed_percent<=100:p.error('SDK speed must be 1..100')
    # Reusing RUN_DIR must never mix sessions or overwrite model inputs.
    if (a.record_dir/'events.jsonl').exists():
        a.record_dir=a.record_dir/('run_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    a.record_dir.mkdir(parents=True,exist_ok=True)
    print('Record directory:',a.record_dir,flush=True)
    def log(v):
        v['unix_time']=time.time()
        with (a.record_dir/'events.jsonl').open('a') as f:f.write(json.dumps(v,default=json_scalar)+'\n')
        if v['kind'] not in ('control','shadow_feedback','feedback_rejected'):print(json.dumps(v,default=json_scalar),flush=True)
    cfg=json.loads(a.config.read_text())
    k=KinematicFrames(a.sim_urdf,a.real_urdf,[cfg[s]['model_from_base'] for s in SIDES])
    # Reserve headroom for temporal blending and smooth changes in path speed.
    job=dict(sim_urdf=a.sim_urdf,real_urdf=a.real_urdf,base=[cfg[s]['model_from_base'] for s in SIDES],
        options=dict(action_hz=a.action_hz,control_hz=a.control_hz,
            velocity_deg_s=a.joint_velocity*.6,acceleration_deg_s2=a.joint_acceleration*.35,
            jerk_deg_s3=a.joint_jerk*.35,linear_speed_m_s=a.linear_speed*.8,
            smooth_window=a.smooth_window,pose_tolerance_mm=a.pose_tolerance_mm,
            pose_tolerance_deg=a.pose_tolerance_deg))
    def save_plan(t,n):
        np.savez(a.record_dir/f'trajectory_{n}.npz',times=t.times,positions=t.positions,
            raw_joint_knots=t.raw_joint_knots,joint_knots=t.joint_knots,knot_times=t.knot_times)
        (a.record_dir/f'trajectory_{n}.json').write_text(json.dumps(t.diagnostics,default=json_scalar,indent=2))
    if a.replay:
        # Last session only: old log directories may contain appended restarts.
        events=[json.loads(s) for s in (a.replay/'events.jsonl').read_text().splitlines()]
        begin=max((i for i,v in enumerate(events) if v['kind']=='start'),default=0)
        for req in [v for v in events[begin:] if v['kind']=='request'][:a.chunks]:
            n=req['round'];states=req['states']
            measured=np.r_[np.deg2rad([states[s]['joints_deg'] for s in SIDES]).ravel(),[states[s]['gripper_mm'] for s in SIDES]]
            t=plan_in_process(job,np.load(a.replay/f'actions_{n}.npy'),measured)
            save_plan(t,n);log(dict(kind='offline_plan',round=n,diagnostics={key:v for key,v in t.diagnostics.items() if key!='ik'}))
        log(dict(kind='offline_complete',hardware_connected=False));return

    import rospy,message_filters
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge
    from PIL import Image as PILImage
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
    import fixed_joint_probe as feedback
    rospy.init_node('openwam_piper_temporal',anonymous=True);bridge=CvBridge();latest=[None]
    subscribers=[message_filters.Subscriber(cfg['topics'][name],Image) for name in ('front','left_image','right_image')]
    sync=message_filters.ApproximateTimeSynchronizer(subscribers,queue_size=10,slop=.10)
    def receive(*messages):latest[0]=([bridge.imgmsg_to_cv2(im,'rgb8') for im in messages],min(im.header.stamp.to_sec() for im in messages))
    sync.registerCallback(receive)
    policy=Policy(a.host,a.port,a.token_file.read_text().strip())
    health_response=policy.session.get(policy.url+'/health',timeout=15);health_response.raise_for_status();health=health_response.json()
    if health.get('action_dim')!=20 or health.get('horizon')!=32:raise RuntimeError('Server must provide OpenWAM Piper32x20 actions')
    # No fixed checkpoint SHA gate: record runtime identity instead.
    response_identity=[None]
    def response_hook(response,*args,**kwargs):
        if response.ok:
            data=response.json();(a.record_dir/('response_'+data['record_id']+'.json')).write_text(json.dumps(data))
            response_identity[0]=data['record_id']
        return response
    policy.session.hooks['response'].append(response_hook)
    arms={s:feedback.C_PiperInterface(can_name='can_'+s) for s in SIDES}
    def check(states):
        reasons={}
        for side,v in states.items():
            try:v['feedback_age_s']=validate_health(v,time.time(),a.feedback_timeout)
            except RuntimeError as exc:log(dict(kind='feedback_fault',side=side,state=v,error=str(exc)));raise
            e=k.physical_delta(matrix(v),k.real.fk(np.deg2rad(v['joints_deg'])));v['fk_consistency']=e
            if e['translation_mm']>a.feedback_fk_mm or e['rotation_deg']>a.feedback_fk_deg:reasons[side]=e
        return reasons
    def observe():
        states=coherent_sample(lambda:{s:snapshot(arm) for s,arm in arms.items()},check,
            lambda states,reasons:log(dict(kind='feedback_rejected',states=states,reasons=reasons)),max_wait_s=min(.025,1/a.control_hz))
        measured=np.r_[np.deg2rad([states[s]['joints_deg'] for s in SIDES]).ravel(),[states[s]['gripper_mm'] for s in SIDES]]
        return states,measured
    planner=ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'))
    network=ThreadPoolExecutor(1)
    def infer_plan(item,states,measured,start,n):
        images,stamp=item;state=model_state_from_feedback(k,measured)
        for name,img in zip(('front','left','right'),images):PILImage.fromarray(img).save(a.record_dir/f'{n}_{name}.png')
        np.save(a.record_dir/f'state_{n}.npy',state)
        log(dict(kind='request',round=n,states=states,state20=state.tolist(),camera_stamp=stamp,prompt=a.prompt))
        actions=policy.infer(images,state,a.prompt);np.save(a.record_dir/f'actions_{n}.npy',actions)
        log(dict(kind='raw_actions_received',round=n,rows=len(actions),record_id=response_identity[0]))
        t=planner.submit(plan_in_process,job,actions,start).result();save_plan(t,n)
        return t
    future=None
    try:
        for arm in arms.values():arm.ConnectPort(piper_init=False)
        time.sleep(.6);states,last_command=observe()
        deadline=time.monotonic()+15
        while latest[0] is None:
            if time.monotonic()>deadline:raise RuntimeError('No synchronized camera observation')
            time.sleep(.03)
        if a.shadow:
            images,stamp=latest[0]
            if rospy.Time.now().to_sec()-stamp>.6:raise RuntimeError('Stale images')
            future=network.submit(infer_plan,(images,stamp),states,last_command.copy(),last_command.copy(),0)
            samples=0;age=0.;began=time.monotonic()
            while not future.done():
                tick=time.monotonic();states,_=observe();samples+=1
                age=max(age,max(v['feedback_age_s'] for v in states.values()))
                log(dict(kind='shadow_feedback',states=states));time.sleep(max(0,1/a.control_hz-(time.monotonic()-tick)))
            t=future.result();log(dict(kind='shadow_complete',motor_commands_sent=False,samples=samples,
                sample_rate_hz=samples/(time.monotonic()-began),max_feedback_age_s=age,trajectory_duration_s=t.duration));return
        for arm in arms.values():
            sent=time.time();arm.MotionCtrl_2(1,1,a.speed_percent);deadline=time.monotonic()+1
            while time.monotonic()<deadline:
                status=arm.GetArmStatus()
                if status.time_stamp>sent and status.arm_status.ctrl_mode==1 and status.arm_status.mode_feed==1:break
                time.sleep(.005)
            else:raise RuntimeError('Joint mode not acknowledged')
        log(dict(kind='start',health=health,mode=a.mode,chunks=a.chunks,control_hz=a.control_hz,
            action_hz=a.action_hz,speed_percent=a.speed_percent,blend_seconds=a.blend_seconds,
            tracking_smooth_seconds=a.tracking_smooth_seconds,no_automatic_disable=True))
        trajectory=None;phase=0.;path_time=0.;request_path=0.;sent_count=0;received=0;integrated=0;completed=0
        last_request=-float('inf');end_since=None;last_gripper={};clock=SmoothPathClock(a.tracking_smooth_seconds)
        tick=time.monotonic();last_tick=tick;stalled_since=None;finished=False
        while not rospy.is_shutdown():
            now=time.monotonic();dt=min(max(0,now-last_tick),1.5/a.control_hz);last_tick=now
            states,measured=observe()
            if future is not None and future.done():
                new=future.result();future=None;received+=1
                if trajectory is None or a.mode=='full_chunk':
                    trajectory=new;phase=0.;integrated+=1;clock=SmoothPathClock(a.tracking_smooth_seconds)
                    log(dict(kind='trajectory_integrated',round=sent_count-1,initial=True,trimmed_path_seconds=0))
                else:
                    merged,detail=fuse_trajectories(trajectory,phase,new,path_time-request_path,k.real,
                        control_hz=a.control_hz,blend_seconds=a.blend_seconds,
                        velocity_deg_s=a.joint_velocity*.8,acceleration_deg_s2=a.joint_acceleration*.5,
                        jerk_deg_s3=a.joint_jerk*.5,linear_speed_m_s=a.linear_speed)
                    log(dict(kind='trajectory_integrated' if merged is not None else 'fusion_deferred',round=sent_count-1,**detail))
                    if merged is not None:
                        trajectory=merged;phase=0.;integrated+=1
                        np.savez(a.record_dir/f'fusion_{sent_count-1}.npz',times=merged.times,positions=merged.positions)
                end_since=None
            can_request=a.mode=='rolling' or trajectory is None
            if future is None and can_request and sent_count<a.chunks and now-last_request>=1/a.inference_rate:
                item=latest[0]
                if item is not None:
                    if rospy.Time.now().to_sec()-item[1]>.6:raise RuntimeError('Stale images')
                    request_path=path_time
                    log(dict(kind='request_dispatched',round=sent_count,path_time=path_time,camera_stamp=item[1]))
                    future=network.submit(infer_plan,item,states,measured.copy(),last_command.copy(),sent_count)
                    sent_count+=1;last_request=now
            joint_lag=float(np.rad2deg(abs(last_command[:12]-measured[:12])).max())
            pose_lag=max(k.physical_delta(matrix(states[s]),k.real.fk(last_command[i*6:(i+1)*6]))['translation_mm'] for i,s in enumerate(SIDES))
            if joint_lag>10 or pose_lag>40:raise RuntimeError('Large measured tracking error; no further targets, no automatic disable')
            advance,desired_rate=clock.advance(dt,joint_lag,pose_lag)
            old_phase=phase
            candidate=last_command.copy()
            if trajectory is not None:
                phase=min(phase+advance,trajectory.duration);candidate=trajectory.sample(phase);path_time+=phase-old_phase
            if np.rad2deg(abs(candidate[:12]-last_command[:12])).max()>a.joint_velocity*dt*1.1+.01:raise RuntimeError('Unexpected command jump')
            for i,s in enumerate(SIDES):
                arms[s].JointCtrl(*[round(float(v)*180/np.pi*1000) for v in candidate[i*6:(i+1)*6]])
                goal=float(candidate[12+i])
                if abs(goal-last_gripper.get(s,measured[12+i]))>.5:
                    arms[s].GripperCtrl(round(goal*1000),500,1,0);last_gripper[s]=goal
            last_command=candidate
            log(dict(kind='control',round=received-1,phase=phase,path_time=path_time,path_rate=clock.rate,
                desired_path_rate=desired_rate,command=candidate.tolist(),states=states,
                joint_lag_deg=joint_lag,pose_lag_mm=pose_lag))
            if trajectory is not None and phase<trajectory.duration and clock.rate<.01:
                stalled_since=now if stalled_since is None else stalled_since
                if now-stalled_since>15:raise RuntimeError('Sustained tracking stall; no automatic disable')
            else:stalled_since=None
            if trajectory is not None and phase>=trajectory.duration:
                near=np.rad2deg(abs(candidate[:12]-measured[:12])).max()<.3 and pose_lag<2
                end_since=(now if end_since is None else end_since) if near else None
                if end_since is not None and now-end_since>=.5:
                    if a.mode=='full_chunk':
                        completed+=1;log(dict(kind='chunk_complete',all_source_rows=32,chunks=completed));trajectory=None;end_since=None
                    elif sent_count>=a.chunks and future is None:finished=True;break
            if a.mode=='full_chunk' and completed>=a.chunks:finished=True;break
            tick+=1/a.control_hz;delay=tick-time.monotonic()
            if delay>0:time.sleep(delay)
            else:tick=time.monotonic()
        log(dict(kind='complete' if finished else 'stopped',mode=a.mode,model_requests=sent_count,model_chunks_received=received,
            integrated_chunks=integrated,completed_full_chunks=completed,motors_left_enabled=True))
    except BaseException as exc:
        log(dict(kind='error',error=str(exc),traceback=traceback.format_exc(),automatic_disable_or_emergency_stop=False));raise
    finally:
        network.shutdown(wait=False,cancel_futures=True);planner.shutdown(wait=False,cancel_futures=True)
        for arm in arms.values():arm.DisconnectPort()


if __name__=='__main__':main()
