"""Hardware-free, full-chunk Piper IK, smoothing and time parameterization."""
from dataclasses import dataclass
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from contract import action_chunk,eef_to_matrix

@dataclass
class Trajectory:
    times: np.ndarray
    positions: np.ndarray  # q_left(rad), q_right(rad), grippers_left/right(mm)
    raw_joint_knots: np.ndarray
    joint_knots: np.ndarray
    knot_times: np.ndarray
    diagnostics: dict

    @property
    def duration(self):return float(self.times[-1])

    def sample(self,t):
        t=float(np.clip(t,0,self.duration))
        return np.array([np.interp(t,self.times,self.positions[:,i]) for i in range(14)])


def _warp(t,end,ramp):
    """C2 joins from a constant endpoint to a running trajectory."""
    t=np.asarray(t,float).copy();r=min(ramp,end/4)
    if r<=0:return t
    start=t<r;finish=t>end-r
    def ramp_value(v):
        s=v/r;return r*(6*s**3-8*s**4+3*s**5)
    t[start]=ramp_value(t[start]);t[finish]=end-ramp_value(end-t[finish])
    return t


def _pose_errors(k,knots,actions):
    errors=[]
    for n,a in enumerate(actions):
        for arm in range(2):
            e=k.physical_delta(k.model_pose(knots[n+1,arm*6:(arm+1)*6],arm),eef_to_matrix(a[arm*10:(arm+1)*10]))
            errors.append((e['translation_mm'],e['rotation_deg']))
    return np.asarray(errors)


def build_trajectory(k,actions,start_q,start_gripper_mm,*,action_hz=10.,control_hz=30.,
                     velocity_deg_s=25.,acceleration_deg_s2=100.,jerk_deg_s3=2000.,
                     linear_speed_m_s=.10,angular_speed_deg_s=30.,smooth_window=5,
                     pose_tolerance_mm=5.,pose_tolerance_deg=5.):
    began=time.monotonic();actions=action_chunk(actions)
    ik_mm=pose_tolerance_mm*.95;ik_deg=pose_tolerance_deg*.95
    if action_hz<=0 or control_hz<action_hz:raise ValueError('Require control_hz >= action_hz > 0')
    if min(velocity_deg_s,acceleration_deg_s2,jerk_deg_s3,linear_speed_m_s,angular_speed_deg_s,pose_tolerance_mm,pose_tolerance_deg)<=0:raise ValueError('Motion limits and pose tolerances must be positive')
    start_q=np.asarray(start_q,float).reshape(2,6);grip=np.asarray(start_gripper_mm,float)
    if grip.shape!=(2,) or np.any(grip<0) or np.any(grip>70.5):raise ValueError('Measured gripper opening outside range')
    lower=np.tile(k.lower,2);upper=np.tile(k.upper,2)
    if np.any(start_q.ravel()<lower-1e-6) or np.any(start_q.ravel()>upper+1e-6):raise ValueError('Start joints outside legal common limits')
    knots=[np.r_[start_q.ravel(),grip]];ik=[]
    for n,row in enumerate(actions):
        qs=[]
        for arm in range(2):
            previous=knots[-1][arm*6:(arm+1)*6]
            candidates=[]
            hold_error=k.physical_delta(k.model_pose(previous,arm),eef_to_matrix(row[arm*10:(arm+1)*10]))
            if hold_error['translation_mm']<.5 and hold_error['rotation_deg']<.25:
                qs.extend(previous);ik.append(dict(row=n,arm=arm,position_mm=hold_error['translation_mm'],rotation_deg=hold_error['rotation_deg'],joint_delta_deg=0.,held_within_tolerance=True));continue
            for bound,regularization in [(25.,.02),(25.,.01),(90.,.003),(180.,.001)]:
                sol=k.solve(eef_to_matrix(row[arm*10:(arm+1)*10]),previous,arm,
                            max_joint_step_deg=bound,joint_regularization=regularization,rotation_weight=.1)
                candidates.append(sol)
                if sol['solver_success'] and sol['position_error_mm']<ik_mm and sol['rotation_error_deg']<ik_deg:break
            valid=[v for v in candidates if v['solver_success'] and v['position_error_mm']<ik_mm and v['rotation_error_deg']<ik_deg]
            if not valid:
                # Seek a nearby feasible pose inside both independent tolerances,
                # rather than loosening a limit when soft weighted IK trades one off.
                goal=eef_to_matrix(row[arm*10:(arm+1)*10]);seed=min(candidates,key=lambda v:v['position_error_mm']+v['rotation_error_deg'])['q']
                def pose_residual(q):
                    pred=k.model_pose(q,arm)
                    return pred[:3,3]-goal[:3,3],(Rotation.from_matrix(goal[:3,:3]).inv()*Rotation.from_matrix(pred[:3,:3])).as_rotvec()
                pm=ik_mm*.000999;pr=np.deg2rad(ik_deg)*.999
                constraints=[dict(type='ineq',fun=lambda q:1-np.sum(pose_residual(q)[0]**2)/pm**2),dict(type='ineq',fun=lambda q:1-np.sum(pose_residual(q)[1]**2)/pr**2)]
                opt=minimize(lambda q:float(np.sum((q-previous)**2)),seed,method='SLSQP',bounds=list(zip(k.lower,k.upper)),constraints=constraints,options=dict(maxiter=120,ftol=1e-10))
                pos,rot=pose_residual(opt.x);pos_mm=float(np.linalg.norm(pos)*1000);rot_deg=float(np.linalg.norm(rot)*180/np.pi)
                if opt.success and pos_mm<ik_mm and rot_deg<ik_deg:
                    valid.append(dict(q=opt.x,solver_success=True,position_error_mm=pos_mm,rotation_error_deg=rot_deg,max_joint_delta_deg=float(np.rad2deg(np.abs(opt.x-previous)).max()),constrained_fallback=True))
            if not valid:
                best=min(candidates,key=lambda v:v['position_error_mm']+v['rotation_error_deg'])
                raise ValueError(f'Row {n} arm {arm}: full target IK rejected ({best["position_error_mm"]:.3f}mm/{best["rotation_error_deg"]:.3f}deg; IK limits {ik_mm:.3f}mm/{ik_deg:.3f}deg); no rows dropped')
            sol=min(valid,key=lambda v:np.linalg.norm(v['q']-previous))
            qs.extend(sol['q']);ik.append(dict(row=n,arm=arm,position_mm=sol['position_error_mm'],rotation_deg=sol['rotation_error_deg'],joint_delta_deg=sol['max_joint_delta_deg']))
        knots.append(np.r_[qs,float(np.clip(row[9],0,1)*70),float(np.clip(row[19],0,1)*70)])
    raw=np.asarray(knots);filtered=raw.copy();weight=0.
    # Full source rows remain as 32 timed knots; no measured-pose fractional clipping.
    delta=np.abs(np.diff(filtered,axis=0));vlim=np.r_[np.full(12,np.deg2rad(velocity_deg_s)),40.,40.]
    alim=np.r_[np.full(12,np.deg2rad(acceleration_deg_s2)),160.,160.]
    jlim=np.r_[np.full(12,np.deg2rad(jerk_deg_s3)),1600.,1600.]
    durations=np.maximum(1/action_hz,np.max(delta/vlim,axis=1))
    stats={}
    for iteration in range(18):
        t=np.r_[0.,np.cumsum(durations)];end=t[-1]
        # Constant phantom endpoints make endpoint velocity zero and avoid overshoot.
        p=PchipInterpolator(np.r_[-.1,t,end+.1],np.vstack([filtered[0],filtered,filtered[-1]]),axis=0)
        count=max(2,int(np.ceil(end*control_hz))+1);sample_t=np.linspace(0,end,count)
        warped=_warp(sample_t,end,.4);values=p(warped);dt=sample_t[1]-sample_t[0]
        knot_times=np.interp(t,warped,sample_t)
        if smooth_window>=3:
            sigma=smooth_window/(3*control_hz*dt)
            smooth=gaussian_filter1d(values,sigma=sigma,axis=0,mode='nearest')
            duration=min(.4,end/4)
            for boundary in (False,True):
                edge_time=end-sample_t if boundary else sample_t
                mask=edge_time<duration;z=edge_time[mask]/duration;blend=10*z**3-15*z**4+6*z**5
                anchor=values[-1] if boundary else values[0]
                smooth[mask]=anchor+(smooth[mask]-anchor)*blend[:,None]
            for alpha in (1.,.5,.25,.125,0.):
                trial=(1-alpha)*values+alpha*smooth
                trial[:,12:]=values[:,12:]  # Keep original gripper timing on the shared path clock.
                trial_knots=np.stack([np.interp(knot_times,sample_t,trial[:,i]) for i in range(14)],axis=1)
                error=_pose_errors(k,trial_knots,actions)
                if error[:,0].max()<=pose_tolerance_mm and error[:,1].max()<=pose_tolerance_deg:
                    values=trial;weight=alpha;break
        v=np.diff(values,axis=0)/dt;a=np.diff(v,axis=0)/dt;j=np.diff(a,axis=0)/dt
        ratios=np.ones(len(values)-1)
        ratios=np.maximum(ratios,np.max(np.abs(v)/vlim,axis=1))
        if len(a):ratios[1:]=np.maximum(ratios[1:],np.sqrt(np.max(np.abs(a)/alim,axis=1)))
        if len(j):ratios[2:]=np.maximum(ratios[2:],np.cbrt(np.max(np.abs(j)/jlim,axis=1)))
        poses=[];cart_ratio=np.ones(len(v))
        for arm in range(2):
            ps=np.stack([k.real.fk(q[arm*6:(arm+1)*6]) for q in values]);poses.append(ps)
            linear=np.linalg.norm(np.diff(ps[:,:3,3],axis=0),axis=1)/dt
            angle=(Rotation.from_matrix(ps[:-1,:3,:3]).inv()*Rotation.from_matrix(ps[1:,:3,:3])).magnitude()/dt
            cart_ratio=np.maximum(cart_ratio,np.maximum(linear/linear_speed_m_s,angle/np.deg2rad(angular_speed_deg_s)))
        ratios=np.maximum(ratios,cart_ratio)
        worst=float(ratios.max())
        if worst<=1.001:
            stats=dict(retime_iterations=iteration+1,max_velocity_deg_s=float(np.rad2deg(np.abs(v[:,:12])).max()),max_acceleration_deg_s2=float(np.rad2deg(np.abs(a[:,:12])).max()) if len(a) else 0,max_jerk_deg_s3=float(np.rad2deg(np.abs(j[:,:12])).max()) if len(j) else 0)
            break
        segments=np.minimum(np.searchsorted(t,_warp(sample_t[:-1],end,.4),side='right')-1,len(durations)-1)
        factors=np.ones(len(durations))
        for segment,ratio in zip(segments,ratios):
            if ratio>1.001:factors[segment]=max(factors[segment],float(ratio)*1.05)
        # Adjacent intervals share PCHIP tangents; retime their boundary together.
        factors=np.maximum(factors,np.r_[1,np.sqrt(factors[:-1])]);factors=np.maximum(factors,np.r_[np.sqrt(factors[1:]),1])
        durations*=factors
    else:raise ValueError('Trajectory retiming did not meet velocity/acceleration/jerk limits')
    if np.any(values[:,:12]<lower-1e-7) or np.any(values[:,:12]>upper+1e-7):raise ValueError('Smoothed trajectory overshoots joint limits')
    actual_knots=np.stack([np.interp(knot_times,sample_t,values[:,i]) for i in range(14)],axis=1)
    errors=_pose_errors(k,actual_knots,actions)
    if errors[:,0].max()>pose_tolerance_mm or errors[:,1].max()>pose_tolerance_deg:raise ValueError("Smoothed target exceeds explicit pose tolerance")
    diagnostics=dict(source_rows=len(actions),all_rows_preserved=True,control_hz=control_hz,action_hz=action_hz,
                     duration_s=float(end),planning_s=time.monotonic()-began,smoothing_weight=weight,pose_tolerance_mm=pose_tolerance_mm,pose_tolerance_deg=pose_tolerance_deg,
                     max_knot_position_error_mm=float(errors[:,0].max()),max_knot_rotation_error_deg=float(errors[:,1].max()),
                     ik=ik,**stats)
    return Trajectory(sample_t,values,raw,actual_knots,knot_times,diagnostics)
