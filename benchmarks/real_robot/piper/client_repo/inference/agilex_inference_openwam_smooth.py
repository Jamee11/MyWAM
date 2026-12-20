"""Full32 smooth client: offline replay by default; --execute requires new onsite authorization.

No enable/disable/reset/emergency-stop calls. Network and IK run off the control
thread. All 32 source rows are retained; tracking lag pauses the common arm /
gripper trajectory clock instead of skipping rows or clipping each target.
"""
import argparse,json,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import multiprocessing
import numpy as np
from agilex_inference_openwam import Policy
from agilex_inference_openwam_bounded import matrix,json_scalar
from kinematic_frames import KinematicFrames
from smooth_trajectory import build_trajectory
from feedback_snapshot import snapshot,coherent_sample,validate_health

SIDES=('left','right')

def model_state_from_feedback(k,measured):
    measured=np.asarray(measured,float)
    if measured.shape!=(14,):raise ValueError('Expected measured 12 joints(rad) plus two gripper openings(mm)')
    return k.state20(measured[:12].reshape(2,6),np.clip(measured[12:]/70,0,1))


def plan_in_process(job,actions,start):
    """Spawned CPU worker: no ROS/SDK, CAN sockets or motor commands."""
    k=KinematicFrames(job['sim_urdf'],job['real_urdf'],job['base'])
    return build_trajectory(k,actions,np.asarray(start[:12]).reshape(2,6),start[12:],**job['options'])


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='210.45.70.21');p.add_argument('--port',type=int,default=37217)
    p.add_argument('--prompt',default='Place the gray bowl onto the green plate.')
    p.add_argument('--token-file',type=Path,default=Path.home()/'openwam_api_token')
    p.add_argument('--config',type=Path,default=Path(__file__).parents[1]/'robot.json')
    p.add_argument('--sim-urdf',type=Path,default=Path(__file__).parents[1]/'logs/place_container_plate_20261105/simulation_piper.urdf')
    p.add_argument('--real-urdf',type=Path,default=Path('/home/ubuntu/kai0_repo/kai0/train_deploy_alignment/inference/agilex/Piper_ros_private-ros-noetic/src/piper_description/urdf/piper_description.urdf'))
    p.add_argument('--record-dir',type=Path,required=True)
    p.add_argument('--replay',type=Path,help='Saved run directory; no ROS, SDK, network or motor commands')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--shadow',action='store_true',help='Live observations and model/planner only; never sends motor commands')
    p.add_argument('--chunks',type=int,default=1)
    p.add_argument('--control_hz',type=float,default=30.)
    p.add_argument('--action_hz',type=float,default=10.)
    p.add_argument('--inference_rate',type=float,default=2.,help='Request ceiling; full32 completion takes precedence')
    p.add_argument('--speed_percent',type=int,default=20)
    p.add_argument('--joint_velocity',type=float,default=25.,help='deg/s')
    p.add_argument('--joint_acceleration',type=float,default=100.,help='deg/s^2')
    p.add_argument('--joint_jerk',type=float,default=2000.,help='deg/s^3')
    p.add_argument('--linear_speed',type=float,default=.10,help='m/s')
    p.add_argument('--smooth_window',type=int,default=5)
    p.add_argument('--pose_tolerance_mm',type=float,default=5.)
    p.add_argument('--pose_tolerance_deg',type=float,default=5.)
    p.add_argument('--feedback_timeout',type=float,default=1.,help='CAN/gripper feedback timeout, seconds')
    p.add_argument('--feedback_fk_mm',type=float,default=10.,help='Controller-vs-FK feedback tolerance; does not change IK tolerance')
    p.add_argument('--feedback_fk_deg',type=float,default=10.)
    return p


def governed_step(trajectory,phase,dt,last_command,measured,pose_lag_mm,control_hz=30.,velocity_deg_s=25.):
    """Advance the shared arm/gripper clock only when physical tracking is close."""
    dt=min(max(0.,float(dt)),1.5/control_hz)
    joint_lag=np.rad2deg(np.abs(last_command[:12]-measured[:12])).max()
    ready=joint_lag<=3 and pose_lag_mm<=10
    candidate=last_command.copy();next_phase=phase
    if trajectory is not None and ready:
        proposed=trajectory.sample(min(phase+dt,trajectory.duration))
        if np.rad2deg(np.abs(proposed[:12]-measured[:12])).max()<=3:
            candidate=proposed;next_phase=min(phase+dt,trajectory.duration)
        else:ready=False
    if np.rad2deg(np.abs(candidate[:12]-last_command[:12])).max()>velocity_deg_s*dt*1.05+.01:raise RuntimeError('Unexpected command jump')
    return candidate,next_phase,not ready


def main():
    p=parser();a=p.parse_args()
    if a.chunks<1 or a.inference_rate<=0 or not 1<=a.speed_percent<=100:p.error('Finite chunks, positive inference rate and SDK speed 1..100 required')
    if min(a.feedback_timeout,a.feedback_fk_mm,a.feedback_fk_deg)<=0:p.error('Feedback thresholds must be positive')
    if sum([bool(a.execute),bool(a.replay),bool(a.shadow)])>1:p.error('Select exactly one of replay, shadow, execute')
    if not a.execute and not a.replay and not a.shadow:p.error('Select --replay/--shadow for validation; movement requires explicit --execute after approval')
    a.record_dir.mkdir(parents=True,exist_ok=True)
    def log(v):
        v['unix_time']=time.time()
        with (a.record_dir/'events.jsonl').open('a') as f:f.write(json.dumps(v,default=json_scalar)+'\n')
        if v['kind'] not in ('control','shadow_feedback'):print(json.dumps(v,default=json_scalar),flush=True)
    cfg=json.loads(a.config.read_text());k=KinematicFrames(a.sim_urdf,a.real_urdf,[cfg[s]['model_from_base'] for s in SIDES])
    def prepare(actions,q,g):
        return build_trajectory(k,actions,q,g,action_hz=a.action_hz,control_hz=a.control_hz,
                                velocity_deg_s=a.joint_velocity,acceleration_deg_s2=a.joint_acceleration,
                                jerk_deg_s3=a.joint_jerk,linear_speed_m_s=a.linear_speed,smooth_window=a.smooth_window,
                                pose_tolerance_mm=a.pose_tolerance_mm,pose_tolerance_deg=a.pose_tolerance_deg)
    def save_plan(t,n):
        np.savez(a.record_dir/f'trajectory_{n}.npz',times=t.times,positions=t.positions,raw_joint_knots=t.raw_joint_knots,joint_knots=t.joint_knots,knot_times=t.knot_times)
        (a.record_dir/f'trajectory_{n}.json').write_text(json.dumps(t.diagnostics,default=json_scalar,indent=2))
    if a.replay:
        events=[json.loads(s) for s in (a.replay/'events.jsonl').read_text().splitlines()]
        for req in [r for r in events if r['kind']=='request'][:a.chunks]:
            n=req['round'];q=np.deg2rad([req['states'][s]['joints_deg'] for s in SIDES]);g=[req['gripper_mm'][s] for s in SIDES]
            trajectory=prepare(np.load(a.replay/f'actions_{n}.npy'),q,g);save_plan(trajectory,n)
            log(dict(kind='offline_plan',round=n,diagnostics={key:value for key,value in trajectory.diagnostics.items() if key!='ik'}))
        log(dict(kind='offline_complete',hardware_connected=False));return

    # Hardware imports are below the offline branch; neither import nor replay can connect.
    import rospy,message_filters
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image
    from PIL import Image as PILImage
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'));import fixed_joint_probe as feedback
    rospy.init_node('openwam_piper_smooth',anonymous=True);bridge=CvBridge();latest=[None]
    subs=[message_filters.Subscriber(cfg['topics'][name],Image) for name in ('front','left_image','right_image')]
    sync=message_filters.ApproximateTimeSynchronizer(subs,20,.15)
    def receive(*messages):latest[0]=([bridge.imgmsg_to_cv2(im,'rgb8') for im in messages],min(im.header.stamp.to_sec() for im in messages))
    sync.registerCallback(receive)
    policy=Policy(a.host,a.port,a.token_file.read_text().strip())
    response=policy.session.get(policy.url+'/health',timeout=15);response.raise_for_status();health=response.json()
    # Reference: targeted8 grounding-guide checkpoint_step_21200; fixed SHA check disabled for daily checkpoint switches.
    # if health.get('checkpoint_sha256')!='d2700d749273d2ac9ee4a0950543a24eae6b94dc9e40d71ebbe6f4c5c00ec116':raise ValueError('Wrong Piper checkpoint')
    def response_hook(response,*args,**kwargs):
        if response.ok:
            data=response.json();(a.record_dir/('response_'+data['record_id']+'.json')).write_text(json.dumps(data))
        return response
    policy.session.hooks['response'].append(response_hook)
    arms={s:feedback.C_PiperInterface(can_name='can_'+s) for s in SIDES};last_gripper={}
    def check_feedback(states):
        reasons={}
        for s,v in states.items():
            try:v['feedback_age_s']=validate_health(v,time.time(),a.feedback_timeout)
            except RuntimeError as exc:
                log(dict(kind='feedback_fault',side=s,state=v,error=str(exc)));raise
            # Contact effort and command/measurement lag are logged, not treated
            # as collision detection. Normal grasping/opening can produce both.
            qi=np.deg2rad(v['joints_deg']);err=k.physical_delta(matrix(v),k.real.fk(qi))
            v['fk_consistency']=err
            if err['translation_mm']>a.feedback_fk_mm or err['rotation_deg']>a.feedback_fk_deg:reasons[s]=err
        return reasons
    def observe():
        states=coherent_sample(lambda:{s:snapshot(arm) for s,arm in arms.items()},check_feedback,
            lambda states,reasons:log(dict(kind='feedback_rejected',states=states,reasons=reasons)),
            max_wait_s=min(.025,1/a.control_hz))
        return states,np.r_[np.deg2rad([states[s]['joints_deg'] for s in SIDES]).ravel(),[states[s]['gripper_mm'] for s in SIDES]]
    def infer_plan(snapshot,start,n):
        images,stamp,states,measured=snapshot
        state=model_state_from_feedback(k,measured)
        for name,img in zip(('front','left','right'),images):PILImage.fromarray(img).save(a.record_dir/f'{n}_{name}.png')
        np.save(a.record_dir/f'state_{n}.npy',state)
        log(dict(kind='request',round=n,states=states,state20=state.tolist(),camera_stamp=stamp))
        actions=policy.infer(images,state,a.prompt);np.save(a.record_dir/f'actions_{n}.npy',actions)
        trajectory=planner_pool.submit(plan_in_process,planner_job,actions,start).result();save_plan(trajectory,n)
        return trajectory
    planner_job=dict(sim_urdf=a.sim_urdf,real_urdf=a.real_urdf,base=[cfg[s]['model_from_base'] for s in SIDES],
                     options=dict(action_hz=a.action_hz,control_hz=a.control_hz,velocity_deg_s=a.joint_velocity,
                                  acceleration_deg_s2=a.joint_acceleration,jerk_deg_s3=a.joint_jerk,
                                  linear_speed_m_s=a.linear_speed,smooth_window=a.smooth_window,
                                  pose_tolerance_mm=a.pose_tolerance_mm,pose_tolerance_deg=a.pose_tolerance_deg))
    planner_pool=ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn'))
    pool=ThreadPoolExecutor(max_workers=1);future=None;trajectory=None;phase=0.;round_idx=0;completed=0;last_request=-float('inf');paused_since=None;end_since=None
    try:
        for arm in arms.values():arm.ConnectPort(piper_init=False)
        time.sleep(.6);states,last_command=observe()
        camera_deadline=time.monotonic()+15
        while latest[0] is None:
            if time.monotonic()>camera_deadline:raise RuntimeError('No synchronized three-camera observation')
            time.sleep(.03)
        if a.shadow:
            images,stamp=latest[0]
            if rospy.Time.now().to_sec()-stamp>.6:raise RuntimeError('Stale shadow images')
            future=pool.submit(infer_plan,(images,stamp,states,last_command.copy()),last_command.copy(),0)
            ages=[];began=time.monotonic();samples=0
            while not future.done():
                tick=time.monotonic();current,_=observe();at=time.time()
                age=max(at-t for v in current.values() for t in v['stamps']);ages.append(age);samples+=1
                log(dict(kind='shadow_feedback',states=current,max_feedback_age_s=age))
                time.sleep(max(0,1/a.control_hz-(time.monotonic()-tick)))
            prepared=future.result()
            log(dict(kind='shadow_complete',motor_commands_sent=False,samples=samples,
                     max_feedback_age_s=max(ages,default=0),sample_rate_hz=samples/(time.monotonic()-began),
                     trajectory_duration_s=prepared.duration))
            return
        # Mode handshake once; the 30Hz loop sends only position/gripper targets.
        for arm in arms.values():
            sent=time.time();arm.MotionCtrl_2(1,1,a.speed_percent);deadline=time.monotonic()+1
            while time.monotonic()<deadline:
                mode=arm.GetArmStatus()
                if mode.time_stamp>sent and int(mode.arm_status.ctrl_mode)==1 and int(mode.arm_status.mode_feed)==1:break
                time.sleep(.005)
            else:raise RuntimeError('Joint mode not acknowledged')
        log(dict(kind='start',health=health,control_hz=a.control_hz,action_hz=a.action_hz,speed_percent=a.speed_percent,chunks=a.chunks,no_automatic_disable=True,
                 feedback_timeout_s=a.feedback_timeout,feedback_fk_mm=a.feedback_fk_mm,feedback_fk_deg=a.feedback_fk_deg))
        tick=time.monotonic();last_tick=tick
        while completed<a.chunks and not rospy.is_shutdown():
            now=time.monotonic();dt=min(now-last_tick,1.5/a.control_hz);last_tick=now
            states,measured=observe()
            if future is not None and future.done():
                trajectory=future.result();future=None;phase=0.;end_since=None
                log(dict(kind='trajectory_ready',round=round_idx,diagnostics={key:value for key,value in trajectory.diagnostics.items() if key!='ik'}))
            if trajectory is None and future is None and now-last_request>=1/a.inference_rate:
                item=latest[0]
                if item is not None:
                    images,stamp=item
                    if rospy.Time.now().to_sec()-stamp>.6:raise RuntimeError('Stale images')
                    future=pool.submit(infer_plan,(images,stamp,states,measured.copy()),last_command.copy(),round_idx);last_request=now
            joint_lag=float(np.rad2deg(np.abs(last_command[:12]-measured[:12])).max());pose_lag=max(k.physical_delta(matrix(states[s]),k.real.fk(last_command[i*6:(i+1)*6]))['translation_mm'] for i,s in enumerate(SIDES))
            candidate,phase,held=governed_step(trajectory,phase,dt,last_command,measured,pose_lag,a.control_hz,a.joint_velocity)
            can_advance=not held
            if not can_advance:
                paused_since=now if paused_since is None else paused_since
                if now-paused_since>3:raise RuntimeError('Tracking stalled; trajectory clock and gripper phase held, no skipping')
            else:paused_since=None
            for i,s in enumerate(SIDES):
                arms[s].JointCtrl(*[round(float(v)*180/np.pi*1000) for v in candidate[i*6:(i+1)*6]])
                goal=float(candidate[12+i])
                if abs(goal-last_gripper.get(s,measured[12+i]))>.5:
                    arms[s].GripperCtrl(round(goal*1000),500,1,0);last_gripper[s]=goal
            last_command=candidate
            log(dict(kind='control',round=round_idx,phase=phase,command=last_command.tolist(),states=states,joint_lag_deg=joint_lag,pose_lag_mm=pose_lag,clock_held=not can_advance))
            if trajectory is not None and phase>=trajectory.duration:
                near=np.rad2deg(np.abs(last_command[:12]-measured[:12])).max()<.3 and pose_lag<2
                end_since=(now if end_since is None else end_since) if near else None
                if end_since is not None and now-end_since>=.5:
                    log(dict(kind='chunk_complete',round=round_idx,all_source_rows=32,states=states));completed+=1;round_idx+=1;trajectory=None;end_since=None
            tick+=1/a.control_hz;delay=tick-time.monotonic()
            if delay>0:time.sleep(delay)
            else:tick=time.monotonic()  # Never burst to catch up missed deadlines.
        log(dict(kind='complete',chunks=completed,motors_left_enabled=True))
    except BaseException as exc:
        log(dict(kind='error',error=str(exc),automatic_disable_or_emergency_stop=False));raise
    finally:
        pool.shutdown(wait=False,cancel_futures=True)
        planner_pool.shutdown(wait=False,cancel_futures=True)
        for arm in arms.values():arm.DisconnectPort()

if __name__=='__main__':main()
