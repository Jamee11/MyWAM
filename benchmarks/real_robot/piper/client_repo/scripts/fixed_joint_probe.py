"""Authorized finite left-arm probe. Never sends disable, home, gripper, or emergency stop."""
from pathlib import Path
import json,time
import numpy as np
from piper_sdk import C_PiperInterface

OUT=Path('/home/ubuntu/client_repo/logs/place_container_plate_20261105/fixed_joint_probe.jsonl')
LIMITS=np.array([[-150,150],[0,179.9],[-169.99,0],[-99.98,99.98],[-69.9,69.9],[-120,120]])

def log(event):
 event['at']=time.time()
 with OUT.open('a') as f:f.write(json.dumps(event)+'\n')
 if event['kind']!='sample':print(json.dumps(event),flush=True)

def state(arm):
 j=arm.GetArmJointMsgs();p=arm.GetArmEndPoseMsgs();s=arm.GetArmStatus();low=arm.GetArmLowSpdInfoMsgs()
 return dict(joints_deg=[getattr(j.joint_state,'joint_'+str(i))/1000 for i in range(1,7)],
  pose_mm_deg=[getattr(p.end_pose,k)/1000 for k in ('X_axis','Y_axis','Z_axis','RX_axis','RY_axis','RZ_axis')],
  stamps=[j.time_stamp,p.time_stamp,s.time_stamp,low.time_stamp],
  enabled=[bool(getattr(low,'motor_'+str(i)).foc_status.driver_enable_status) for i in range(1,7)],
  status={k:int(getattr(s.arm_status,k)) for k in ('ctrl_mode','arm_status','mode_feed','motion_status','err_code')})

def fresh(s):
 if any(not 0<=time.time()-t<.3 for t in s['stamps']):raise RuntimeError('Stale CAN feedback')
 if s['status']['arm_status'] or s['status']['err_code']:raise RuntimeError('Controller fault: '+str(s['status']))

def send(arm,target,speed_percent=1):
 if np.any(target<LIMITS[:,0]) or np.any(target>LIMITS[:,1]):raise ValueError('Target outside existing limits')
 mode_sent=time.time()
 if not 1<=speed_percent<=10:raise ValueError("Speed must be 1..10 percent")
 arm.MotionCtrl_2(1,1,speed_percent)
 deadline=time.monotonic()+1
 while time.monotonic()<deadline:
  feedback=arm.GetArmStatus()
  if feedback.time_stamp>mode_sent and int(feedback.arm_status.ctrl_mode)==1 and int(feedback.arm_status.mode_feed)==1:
   break
  time.sleep(.005)
 else:raise RuntimeError('Joint control mode not acknowledged; no target sent')
 arm.JointCtrl(*[round(float(v)*1000) for v in target])

def wait(arm,target,label):
 start=time.monotonic();stable=0
 while time.monotonic()-start<12:
  s=state(arm);log(dict(kind='sample',stage=label,state=s));fresh(s)
  if not all(s['enabled']):raise RuntimeError('Arm lost enable; no further targets will be sent')
  err=float(np.max(np.abs(np.array(s['joints_deg'])-target)))
  stable=stable+1 if err<.08 and s['status']['motion_status']==0 and s['status']['ctrl_mode']==1 else 0
  if stable>=5:
   log(dict(kind='reached',stage=label,max_joint_error_deg=err,state=s));return s
  time.sleep(.02)
 raise RuntimeError('Target not confirmed; no further targets, no auto disable/emergency stop')

def main():
 arm=C_PiperInterface(can_name='can_left');arm.ConnectPort(piper_init=False)
 try:
  time.sleep(.8);s=state(arm);fresh(s);log(dict(kind='before',state=s))
  if any(s['enabled']) and not all(s['enabled']):raise RuntimeError('Partial arm enable')
  before=np.array(s['joints_deg']);legal=np.clip(before,LIMITS[:,0],LIMITS[:,1])
  if np.max(np.abs(legal-before))>3:raise ValueError('Initial correction exceeds authorized small range')
  log(dict(kind='enable_and_legalize_plan',speed_percent=1,target_joint_deg=legal.tolist(),delta_joint_deg=(legal-before).tolist()))
  if not all(s['enabled']):
   arm.EnableArm(7)
  start=time.monotonic()
  while time.monotonic()-start<3:
   s=state(arm);fresh(s)
   if all(s['enabled']):break
   time.sleep(.05)
  else:raise RuntimeError('Enable was not confirmed')
  send(arm,legal)  # Controller accepts the target after enable is confirmed.
  wait(arm,legal,'initial_legalization')
  target=legal.copy();target[0]+=.5
  log(dict(kind='fixed_probe_plan',speed_percent=1,target_joint_deg=target.tolist(),j1_delta_deg=.5))
  send(arm,target);after=wait(arm,target,'j1_plus_half_degree')
  log(dict(kind='complete',left_remains_enabled=True,right_enable_sent=False,gripper_command_sent=False,state=after))
 except BaseException as exc:
  log(dict(kind='error',error=str(exc),state=state(arm),automatic_disable_or_emergency_stop=False));raise
 finally:arm.DisconnectPort()

if __name__=='__main__':main()
