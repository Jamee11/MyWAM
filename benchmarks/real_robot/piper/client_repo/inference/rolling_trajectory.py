"""Hardware-free joint-space rolling fusion and a smooth shared path clock.

Raw EEF predictions and measured model inputs are never modified here.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from smooth_trajectory import Trajectory


@dataclass
class SmoothPathClock:
    tau: float = .30
    first: float = 0.
    rate: float = 0.

    def advance(self, dt, joint_lag_deg, pose_lag_mm):
        # Two cascaded low-pass stages: changes in tracking lag cannot switch
        # trajectory velocity directly between zero and full speed each tick.
        desired = float(np.clip(min((6.-joint_lag_deg)/4., (30.-pose_lag_mm)/20.), 0, 1))
        if dt <= 0:
            return 0., desired
        decay = np.exp(-dt/self.tau)
        first_before = self.first
        self.first = desired+(self.first-desired)*decay
        self.rate = desired+(self.rate-desired)*decay+(first_before-desired)*(dt/self.tau)*decay
        self.rate = float(np.clip(self.rate,0,1))
        return self.rate*dt, desired


def sample_many(trajectory, times):
    return np.stack([np.interp(times,trajectory.times,trajectory.positions[:,i]) for i in range(14)],axis=1)


def fk_many(chain, q):
    """Vectorized equivalent of real URDF FK, avoiding per-point Python IK/FK."""
    result = np.broadcast_to(np.eye(4),(len(q),4,4)).copy()
    for origin,idx,axis in chain.chain:
        result = result@origin
        if idx is not None:
            turn = np.broadcast_to(np.eye(4),(len(q),4,4)).copy()
            turn[:,:3,:3] = Rotation.from_rotvec(q[:,idx,None]*axis).as_matrix()
            result = result@turn
    return result


def motion_ratios(values, dt, chain, *, velocity_deg_s, acceleration_deg_s2,
                  jerk_deg_s3, linear_speed_m_s=.10, angular_speed_deg_s=30.):
    limits=(np.r_[np.full(12,np.deg2rad(velocity_deg_s)),40.,40.],
            np.r_[np.full(12,np.deg2rad(acceleration_deg_s2)),160.,160.],
            np.r_[np.full(12,np.deg2rad(jerk_deg_s3)),1600.,1600.])
    ratios=[];derivative=values
    for limit in limits:
        derivative=np.diff(derivative,axis=0)/dt
        ratios.append(float(np.max(np.abs(derivative)/limit)) if len(derivative) else 0.)
    cartesian=0.
    for arm in range(2):
        poses=fk_many(chain,values[:,arm*6:(arm+1)*6])
        linear=np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1)/dt
        angular=(Rotation.from_matrix(poses[:-1,:3,:3]).inv()*Rotation.from_matrix(poses[1:,:3,:3])).magnitude()/dt
        cartesian=max(cartesian,float(linear.max()/linear_speed_m_s),float(angular.max()/np.deg2rad(angular_speed_deg_s)))
    return dict(velocity=ratios[0],acceleration=ratios[1],jerk=ratios[2],cartesian=cartesian)


def fuse_trajectories(old, phase, new, age, chain, *, control_hz=30.,blend_seconds=1.5,
                      velocity_deg_s=20.,acceleration_deg_s2=50.,jerk_deg_s3=1000.,
                      linear_speed_m_s=.10):
    """Align in executed path seconds, then C2-blend old tail into new plan.

    Unlike Kai0's 50-step/30Hz queue, OpenWAM's action clock may be 5Hz
    and IK-retimed. Never use 30Hz publication counts as action row indices.
    Returns None when a late/new plan cannot be fused within motion limits;
    the caller continues the already accepted old trajectory in that case.
    """
    remaining=new.duration-age
    if age<0 or remaining<=max(.2,2/control_hz):
        return None,dict(reason='prediction_outdated',trimmed_path_seconds=age)
    count=max(5,int(np.ceil(remaining*control_hz))+1)
    times=np.linspace(0,remaining,count);dt=times[1]-times[0]
    old_values=sample_many(old,phase+times)
    new_values=sample_many(new,age+times)
    lower=np.tile(chain.lower,2);upper=np.tile(chain.upper,2)
    trials=sorted(set(min(remaining,t) for t in (blend_seconds,blend_seconds*1.5,blend_seconds*2,blend_seconds*3,blend_seconds*4,remaining)))
    attempts=[]
    for window in trials:
        z=np.clip(times/window,0,1);weight=10*z**3-15*z**4+6*z**5
        values=old_values+(new_values-old_values)*weight[:,None]
        if np.any(values[:,:12]<lower-1e-7) or np.any(values[:,:12]>upper+1e-7):
            raise ValueError('Joint-space fusion violated real URDF limits')
        ratios=motion_ratios(values,dt,chain,velocity_deg_s=velocity_deg_s,
            acceleration_deg_s2=acceleration_deg_s2,jerk_deg_s3=jerk_deg_s3,
            linear_speed_m_s=linear_speed_m_s)
        attempts.append(dict(window_s=window,ratios=ratios))
        if max(ratios.values())<=1.01:
            diagnostics=dict(source_rows=32,all_rows_preserved=False,rolling_fusion=True,
                trimmed_path_seconds=float(age),blend_seconds=window,remaining_seconds=remaining,
                trimmed_source_rows=int(np.searchsorted(new.knot_times[1:],age,side='right')),
                ratios=ratios,attempts=attempts)
            return Trajectory(times,values,new.raw_joint_knots,new.joint_knots,
                              new.knot_times,diagnostics),diagnostics
    return None,dict(reason='no_smooth_fusion_within_limits',trimmed_path_seconds=age,attempts=attempts)
