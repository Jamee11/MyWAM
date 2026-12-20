"""Explicitly authorized smooth joint-zero reset; does not disable motors."""
import sys,time,json
from pathlib import Path
import numpy as np
sys.path[:0]=['/home/ubuntu/client_repo/scripts','/home/ubuntu/client_repo/inference']
import fixed_joint_probe as probe
from feedback_snapshot import snapshot
from kinematic_frames import UrdfChain
from reset_joint_plan import reset_start
ROOT=Path('/home/ubuntu/client_repo/logs/resets')/time.strftime('%Y%m%d_%H%M%S');ROOT.mkdir(parents=True,exist_ok=True)
def log(v):
 v['unix_time']=time.time()
 with (ROOT/'reset_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
 if v['kind']!='sample':print(json.dumps(v),flush=True)
arms={s:probe.C_PiperInterface(can_name='can_'+s) for s in ('left','right')}
def read():
 r={s:snapshot(a) for s,a in arms.items()}
 for s,v in r.items():
  probe.fresh(v)
  if not all(v['enabled']):raise RuntimeError(s+' lost enable; reset stopped')
 return r
try:
 for a in arms.values():a.ConnectPort(piper_init=False)
 time.sleep(.6);before=read();q0={s:np.array(v['joints_deg']) for s,v in before.items()};g0={s:v['gripper_mm'] for s,v in before.items()}
 k=UrdfChain('/home/ubuntu/kai0_repo/kai0/train_deploy_alignment/inference/agilex/Piper_ros_private-ros-noetic/src/piper_description/urdf/piper_description.urdf')
 legal={};corrections={}
 for s,q in q0.items():
  try:legal[s],corrections[s]=reset_start(q,np.rad2deg(k.lower),np.rad2deg(k.upper))
  except RuntimeError as exc:raise RuntimeError(s+' '+str(exc)) from exc
 duration=max(3.,max(np.abs(q).max()*1.875/30 for q in q0.values()))
 paths={s:np.stack([k.fk(np.deg2rad(q)*(1-u))[:3,3] for u in np.linspace(0,1,301)]) for s,q in legal.items()}
 correction_mm={s:float(np.linalg.norm(k.fk(np.deg2rad(q0[s]))[:3,3]-p[0])*1000) for s,p in paths.items()}
 duration=max(duration,max(float(np.linalg.norm(np.diff(p,axis=0),axis=1).max()*300*1.875/.16) for p in paths.values()))
 log(dict(kind='reset_plan',before=before,target_joints_deg=[0]*6,duration_s=duration,speed_percent=40,xyz_bounds_m={s:[p.min(0).tolist(),p.max(0).tolist()] for s,p in paths.items()},initial_bounded_targets_deg={s:q.tolist() for s,q in legal.items()},initial_correction_deg={s:q.tolist() for s,q in corrections.items()},initial_correction_mm=correction_mm,start_tolerance_deg=3.,automatic_disable=False))
 for a in arms.values():
  sent=time.time();a.MotionCtrl_2(1,1,40);deadline=time.monotonic()+1
  while time.monotonic()<deadline:
   m=a.GetArmStatus()
   if m.time_stamp>sent and m.arm_status.ctrl_mode==1 and m.arm_status.mode_feed==1:break
   time.sleep(.005)
  else:raise RuntimeError('Reset joint mode not acknowledged')
 phase=0.;start=time.monotonic();tick=start;last=start;previous={s:q.copy() for s,q in q0.items()};grips=g0.copy()
 while phase<duration:
  now=time.monotonic();dt=min(now-last,.05);last=now;states=read()
  lag=max(float(np.abs(previous[s]-states[s]['joints_deg']).max()) for s in arms)
  if lag<=5:phase=min(duration,phase+dt)
  if now-start>duration+20:raise RuntimeError('Reset tracking timeout; no disable sent')
  u=phase/duration;blend=10*u**3-15*u**4+6*u**5
  for s,a in arms.items():
   q=legal[s]*(1-blend);a.JointCtrl(*[round(float(v)*1000) for v in q]);previous[s]=q
   g=g0[s]+(70-g0[s])*min(1,phase/3)
   if abs(g-grips[s])>.5:a.GripperCtrl(round(g*1000),500,1,0);grips[s]=g
  log(dict(kind='sample',phase=phase,states=states,max_joint_lag_deg=lag))
  tick+=1/30;time.sleep(max(0,tick-time.monotonic()))
 stable=None;deadline=time.monotonic()+10
 while time.monotonic()<deadline:
  states=read();err=max(float(np.abs(v['joints_deg']).max()) for v in states.values())
  if err<.3:
   if stable is None:stable=time.monotonic()
   if time.monotonic()-stable>=.5:break
  else:stable=None
  time.sleep(.04)
 else:raise RuntimeError('Zero arrival not confirmed; no disable sent')
 log(dict(kind='reset_complete',states=states,max_joint_error_deg=err,motors_remain_enabled=True))
except BaseException as exc:
 log(dict(kind='reset_error',error=str(exc),automatic_disable=False));raise
finally:
 for a in arms.values():a.DisconnectPort()
