"""Piper finite-step SDK client. No enable, disable, reset, or emergency-stop commands."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from agilex_inference_openwam import Policy
from contract import eef_to_matrix
from kinematic_frames import KinematicFrames

SIDES=('left','right')

def json_scalar(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError('Unsupported event value: '+type(value).__name__)


def matrix(v):
    p=np.array(v['pose_mm_deg']);t=np.eye(4)
    t[:3,3]=p[:3]/1000;t[:3,:3]=Rotation.from_euler('xyz',p[3:],degrees=True).as_matrix()
    return t


def plan(k,action,states,grips,anchors):
    out=[]
    for i,side in enumerate(SIDES):
        q=np.deg2rad(states[side]['joints_deg']);desired=eef_to_matrix(action[10*i:10*i+10]);observed=matrix(states[side])
        raw_delta=k.physical_delta(k.model_pose(q,i),desired)
        sol=k.solve(desired,q,i,max_joint_step_deg=3.,joint_regularization=.01)
        delta=k.physical_delta(observed,sol['real_pose']);travel=k.physical_delta(anchors[side],sol['real_pose'])
        consistency=k.physical_delta(observed,k.real.fk(q))
        grip=float(np.clip(action[10*i+9],0,1)*70)
        reasons=[]
        if not sol['solver_success'] or sol['position_error_mm']>=2 or sol['rotation_error_deg']>=1:reasons.append('IK residual exceeds existing 2mm/1deg pose tolerance')
        if raw_delta['translation_mm']>10 or raw_delta['rotation_deg']>5:reasons.append('Raw model target exceeds 10mm/5deg step')
        if delta['translation_mm']>10 or delta['rotation_deg']>5:reasons.append('Physical target exceeds 10mm/5deg step')
        if sol['max_joint_delta_deg']>3.001:reasons.append('Joint step exceeds 3deg')
        if travel['translation_mm']>300:reasons.append('Physical target exceeds 300mm session travel')
        if consistency['translation_mm']>2 or consistency['rotation_deg']>2:reasons.append('Real FK disagrees with measured controller pose')
        if abs(grip-grips[side])>5:reasons.append('Gripper opening step exceeds 5mm')
        out.append(dict(side=side,accepted=not reasons,reasons=reasons,q_deg=np.rad2deg(sol['q']).tolist(),gripper_mm=grip,
                        raw_model_delta=raw_delta,physical_delta=delta,session_travel=travel,fk_consistency=consistency,
                        ik_position_error_mm=sol['position_error_mm'],ik_rotation_error_deg=sol['rotation_error_deg'],
                        max_joint_delta_deg=sol['max_joint_delta_deg']))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='210.45.70.21');p.add_argument('--port',type=int,default=37217)
    p.add_argument('--prompt',default='Place the gray bowl onto the green plate.')
    p.add_argument('--token-file',type=Path,default=Path.home()/'openwam_api_token')
    p.add_argument('--config',type=Path,default=Path(__file__).parents[1]/'robot.json')
    p.add_argument('--sim-urdf',type=Path,default=Path(__file__).parents[1]/'logs/place_container_plate_20261105/simulation_piper.urdf')
    p.add_argument('--real-urdf',type=Path,default=Path('/home/ubuntu/kai0_repo/kai0/train_deploy_alignment/inference/agilex/Piper_ros_private-ros-noetic/src/piper_description/urdf/piper_description.urdf'))
    p.add_argument('--record-dir',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1);p.add_argument('--chunk_size',type=int,default=2)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--stream',action='store_true',help='Process every chunk row at the target update rate, recording tracking lag')
    p.add_argument('--publish_rate',type=float,default=5.)
    p.add_argument('--speed_percent',type=int,default=3)
    a=p.parse_args()
    if a.publish_rate<=0 or not 1<=a.speed_percent<=10:p.error('Positive rate and SDK speed 1..10 percent required')
    if a.steps<1 or not 1<=a.chunk_size<=32:p.error('Use finite steps>=1 and chunk_size 1..32')
    a.record_dir.mkdir(parents=True,exist_ok=True)
    def log(v):
        v['unix_time']=time.time()
        with (a.record_dir/'events.jsonl').open('a') as f:f.write(json.dumps(v,default=json_scalar)+'\n')
        if v['kind']!='feedback':print(json.dumps(v,default=json_scalar),flush=True)
    policy=Policy(a.host,a.port,a.token_file.read_text().strip())
    health=policy.session.get(policy.url+'/health',timeout=15);health.raise_for_status();h=health.json()
    if h.get('checkpoint_sha256')!='1199cc8926d3e39509f4bc43f7024b8c4d279c510dc7e8aec24a72324ed8b4a7':raise ValueError('Wrong model checkpoint')
    cfg=json.loads(a.config.read_text());k=KinematicFrames(a.sim_urdf,a.real_urdf,[cfg[s]['model_from_base'] for s in SIDES])
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
    import fixed_joint_probe as probe
    import rospy,message_filters
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image
    from PIL import Image as PILImage
    rospy.init_node('openwam_piper_bounded',anonymous=True);bridge=CvBridge();latest=[None]
    subs=[message_filters.Subscriber(cfg['topics'][name],Image) for name in ('front','left_image','right_image')]
    sync=message_filters.ApproximateTimeSynchronizer(subs,20,.15)
    def receive(*images):latest[0]=([bridge.imgmsg_to_cv2(im,'rgb8') for im in images],min(im.header.stamp.to_sec() for im in images))
    sync.registerCallback(receive)
    arms={s:probe.C_PiperInterface(can_name='can_'+s) for s in SIDES}
    gripper_goals={}
    def observe(require_enabled):
        states={s:probe.state(arm) for s,arm in arms.items()};grips={}
        for s,v in states.items():
            probe.fresh(v)
            if require_enabled and not all(v['enabled']):raise RuntimeError(s+' not fully enabled; client never enables hardware')
            g=arms[s].GetArmGripperMsgs()
            if not 0<=time.time()-g.time_stamp<.3:raise RuntimeError('Stale gripper feedback')
            grips[s]=float(g.gripper_state.grippers_angle/1000)
            v['gripper_mm']=grips[s];v['gripper_effort']=float(g.gripper_state.grippers_effort/1000);v['gripper_status']=int(g.gripper_state.status_code)
            if v['gripper_status']&63:raise RuntimeError(s+' gripper fault')
            goal=gripper_goals.get(s,grips[s])
            if require_enabled and goal>=65 and goal-grips[s]>2 and abs(v['gripper_effort'])>.2:raise RuntimeError(s+' unexpected contact while holding gripper open; no further motion targets')
        return states,grips
    def record_response(response,*args,**kwargs):
        if response.ok:
            result=response.json();(a.record_dir/('response_'+result['record_id']+'.json')).write_text(json.dumps(result))
        return response
    policy.session.hooks['response'].append(record_response)
    try:
        for arm in arms.values():arm.ConnectPort(piper_init=False)
        time.sleep(.6);states,grips=observe(a.execute);anchors={s:matrix(v) for s,v in states.items()}
        log(dict(kind='start',execute=a.execute,health=h,states=states,speed_percent=a.speed_percent,publish_rate=a.publish_rate,stream=a.stream,ik_tolerance_mm_deg=[2,1],
                 limits=dict(eef_step_mm=10,eef_step_deg=5,joint_step_deg=3,session_travel_mm=300,gripper_step_mm=5)))
        deadline=time.monotonic()+15
        while latest[0] is None:
            if time.monotonic()>deadline:raise RuntimeError('No synchronized three-camera observation')
            time.sleep(.03)
        for round_idx in range(a.steps):
            images,stamp=latest[0]
            if rospy.Time.now().to_sec()-stamp>.6:raise RuntimeError('Stale camera observation')
            states,grips=observe(a.execute);q=[np.deg2rad(states[s]['joints_deg']) for s in SIDES]
            state=k.state20(q,[float(np.clip(grips[s]/70,0,1)) for s in SIDES])
            np.save(a.record_dir/f'state_{round_idx}.npy',state)
            for name,img in zip(('front','left','right'),images):PILImage.fromarray(img).save(a.record_dir/f'{round_idx}_{name}.png')
            log(dict(kind='request',round=round_idx,states=states,gripper_mm=grips,camera_stamp=stamp,state20=state.tolist(),prompt=a.prompt))
            actions=policy.infer(images,state,a.prompt);np.save(a.record_dir/f'actions_{round_idx}.npy',actions)
            previous_source=[k.model_pose(q[i],i) for i in range(2)]
            for step in range(a.chunk_size):
                tick=time.monotonic()
                states,grips=observe(a.execute)
                source=actions[step].copy();waypoint=source.copy();starts=[];goals=[];fraction=1.
                for i,side in enumerate(SIDES):
                    start_pose=k.model_pose(np.deg2rad(states[side]['joints_deg']),i);goal=eef_to_matrix(source[10*i:10*i+10])
                    raw=k.physical_delta(start_pose,goal)
                    if a.stream:
                        path_delta=k.physical_delta(previous_source[i],goal)
                        if path_delta['translation_mm']>40 or path_delta['rotation_deg']>15:raise RuntimeError('Discontinuity in original chunk exceeds 40mm/15deg')
                        previous_source[i]=goal.copy()
                    elif raw['translation_mm']>10 or raw['rotation_deg']>5:raise RuntimeError('Original model target exceeds 10mm/5deg')
                    fraction=min(fraction,(5 if a.stream else 2)/max(raw['translation_mm'],1e-9),1/max(raw['rotation_deg'],1e-9),5/max(abs(70*source[10*i+9]-grips[side]),1e-9))
                    starts.append(start_pose);goals.append(goal)
                for i,side in enumerate(SIDES):
                    t=starts[i].copy();t[:3,3]+=fraction*(goals[i][:3,3]-t[:3,3])
                    t[:3,:3]=Slerp([0,1],Rotation.from_matrix(np.stack([starts[i][:3,:3],goals[i][:3,:3]])))([fraction]).as_matrix()[0]
                    waypoint[10*i:10*i+10]=np.r_[t[:3,3],t[:3,0],t[:3,1],grips[side]/70+fraction*(source[10*i+9]-grips[side]/70)]
                log(dict(kind='interpolated_absolute_target',step=step,fraction=fraction,source_eef20=source.tolist(),waypoint_eef20=waypoint.tolist()))
                proposed=plan(k,waypoint,states,grips,anchors)
                log(dict(kind='plan',round=round_idx,step=step,arms=proposed))
                for refinement in range(3):
                    if all(x['accepted'] for x in proposed):break
                    fraction*=.5
                    for i,side in enumerate(SIDES):
                        t=starts[i].copy();t[:3,3]+=fraction*(goals[i][:3,3]-t[:3,3])
                        t[:3,:3]=Slerp([0,1],Rotation.from_matrix(np.stack([starts[i][:3,:3],goals[i][:3,:3]])))([fraction]).as_matrix()[0]
                        waypoint[10*i:10*i+10]=np.r_[t[:3,3],t[:3,0],t[:3,1],grips[side]/70+fraction*(source[10*i+9]-grips[side]/70)]
                    proposed=plan(k,waypoint,states,grips,anchors)
                    log(dict(kind='refined_plan',round=round_idx,step=step,fraction=fraction,arms=proposed))
                if not all(x['accepted'] for x in proposed):
                    log(dict(kind='blocked',round=round_idx,step=step,command_sent=False));return
                if not a.execute:continue
                current,_=observe(True)
                if a.stream:
                    for item in proposed:
                        side=item['side'];delta_now=k.physical_delta(matrix(current[side]),k.real.fk(np.deg2rad(item['q_deg'])))
                        if np.max(np.abs(np.array(current[side]['joints_deg'])-item['q_deg']))>3.001 or delta_now['translation_mm']>10 or delta_now['rotation_deg']>5:raise RuntimeError('Latest feedback rejects planned physical step; no target sent')
                elif any(np.max(np.abs(np.array(current[side]['joints_deg'])-states[side]['joints_deg']))>.1 for side in SIDES):raise RuntimeError('Robot moved during planning; no target sent')
                sent=time.time()
                for item in proposed:probe.send(arms[item['side']],np.array(item['q_deg']),speed_percent=a.speed_percent)
                for item in proposed:
                    if abs(item['gripper_mm']-grips[item['side']])>.5:
                        arms[item['side']].GripperCtrl(round(item['gripper_mm']*1000),500,1,0)
                        gripper_goals[item['side']]=item['gripper_mm']
                if a.stream:
                    feedback,_=observe(True)
                    log(dict(kind='stream_target_sent',round=round_idx,step=step,states=feedback,absolute_target_fraction=fraction,source_eef20=source.tolist(),planned_joint_deg={x['side']:x['q_deg'] for x in proposed}))
                    time.sleep(max(0,1/a.publish_rate-(time.monotonic()-tick)))
                    continue
                deadline=time.monotonic()+12;stable=0;quiet=[]
                while time.monotonic()<deadline:
                    feedback,_=observe(True);error={x['side']:float(np.max(np.abs(np.array(feedback[x['side']]['joints_deg'])-x['q_deg']))) for x in proposed}
                    log(dict(kind='feedback',round=round_idx,step=step,states=feedback,joint_error_deg=error))
                    good=all(error[s]<.3 and feedback[s]['status']['motion_status']==0 and all(t>sent for t in feedback[s]['stamps']) for s in SIDES)
                    stable=stable+1 if good else 0
                    if stable>=5:break
                    near=all(error[s]<.3 and feedback[s]['status']['ctrl_mode']==1 and feedback[s]['status']['mode_feed']==1 and all(t>sent for t in feedback[s]['stamps']) for s in SIDES)
                    quiet=quiet+[(time.monotonic(),feedback)] if near else []
                    if quiet and quiet[-1][0]-quiet[0][0]>=.5:
                        stationary=True
                        for side in SIDES:
                            js=np.array([x[1][side]['joints_deg'] for x in quiet]);ps=np.array([x[1][side]['pose_mm_deg'][:3] for x in quiet]);ts=np.array([x[1][side]['stamps'] for x in quiet])
                            stationary=stationary and np.ptp(js,axis=0).max()<=.02 and np.ptp(ps,axis=0).max()<=.1 and np.all(np.diff(ts,axis=0)>0)
                        if stationary:break
                        quiet=quiet[-1:]
                    time.sleep(.03)
                else:raise RuntimeError('Execution not confirmed; no further targets will be sent')
                log(dict(kind='executed',round=round_idx,step=step,states=feedback,joint_error_deg=error,controller_ack={side:feedback[side]['status']['motion_status']==0 for side in SIDES},absolute_target_fraction=fraction))
        log(dict(kind='complete',executed=a.execute,rounds=a.steps,prefix=a.chunk_size))
    except BaseException as exc:
        log(dict(kind='error',error=str(exc),automatic_disable_or_emergency_stop=False));raise
    finally:
        for arm in arms.values():arm.DisconnectPort()

if __name__=='__main__':main()
