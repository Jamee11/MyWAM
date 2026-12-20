"""Offline-safe Piper retargeting through corresponding measured joint angles.

The saved RoboTwin EEF is the SAPIEN joint frame, not URDF link6. Real and
simulation URDF geometry differ, so one zero-aligned rigid transform is not
exact away from zero. This module never imports ROS/SDK or sends commands.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

JOINT_FRAME = np.eye(4)
JOINT_FRAME[:3, :3] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]


def transform(xyz, rotation):
    t = np.eye(4)
    t[:3, 3], t[:3, :3] = xyz, rotation
    return t


class UrdfChain:
    """URDF base-to-link6 FK; all lengths in metres, angles in radians."""
    def __init__(self, path, tip='link6'):
        joints = ET.parse(Path(path)).getroot().findall('joint')
        by_child = {j.find('child').get('link'): j for j in joints}
        self.chain, self.lower, self.upper = [], np.zeros(6), np.zeros(6)
        child = tip
        while child in by_child:
            joint = by_child[child]
            origin = joint.find('origin')
            xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            typ = joint.get('type')
            idx, axis = None, None
            if typ != 'fixed':
                name = joint.get('name')
                if typ != 'revolute' or name not in [f'joint{i}' for i in range(1, 7)]:
                    raise ValueError(f'Unsupported link6 chain joint: {name}/{typ}')
                idx = int(name[5:]) - 1
                axis_node = joint.find('axis')
                axis = np.fromstring(axis_node.get('xyz', '1 0 0'), sep=' ') if axis_node is not None else np.array([1., 0., 0.])
                axis /= np.linalg.norm(axis)
                limits = joint.find('limit')
                self.lower[idx], self.upper[idx] = float(limits.get('lower')), float(limits.get('upper'))
            self.chain.append((transform(xyz, Rotation.from_euler('xyz', rpy).as_matrix()), idx, axis))
            child = joint.find('parent').get('link')
        self.chain.reverse()
        if sorted(i for _, i, _ in self.chain if i is not None) != list(range(6)):
            raise ValueError('Expected six Piper joints in link6 chain')

    def fk(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('Expected six finite joint angles in radians')
        out = np.eye(4)
        for origin, idx, axis in self.chain:
            out = out @ origin
            if idx is not None:
                out = out @ transform(np.zeros(3), Rotation.from_rotvec(axis*q[idx]).as_matrix())
        return out


class KinematicFrames:
    def __init__(self, sim_urdf, real_urdf, model_from_base):
        self.sim, self.real = UrdfChain(sim_urdf), UrdfChain(real_urdf)
        self.base = [np.asarray(t, dtype=float) for t in model_from_base]
        self.lower = np.maximum(self.sim.lower, self.real.lower)
        self.upper = np.minimum(self.sim.upper, self.real.upper)
        self.tool_inverse = np.linalg.inv(JOINT_FRAME)

    def model_pose(self, q, arm):
        return self.base[arm] @ self.sim.fk(q) @ JOINT_FRAME

    def state20(self, joints, grippers):
        values = []
        for arm in range(2):
            t = self.model_pose(joints[arm], arm)
            g = float(grippers[arm])
            if not 0 <= g <= 1:
                raise ValueError('Grippers must be measured open fractions in [0,1]')
            values.extend(np.r_[t[:3, 3], t[:3, 0], t[:3, 1], g])
        return np.asarray(values, np.float32)

    def solve(self, desired_model_pose, q_reference, arm, max_joint_step_deg=3., joint_regularization=0., rotation_weight=.05):
        """Resolve an absolute model target, with a local bounded IK branch.

        A failed IK is returned as failed; the requested EEF is never clipped.
        The physical target comes from the real URDF at the solved joints.
        """
        desired = np.linalg.inv(self.base[arm]) @ desired_model_pose @ self.tool_inverse
        reference = np.asarray(q_reference, float)
        bound = np.deg2rad(max_joint_step_deg)
        lo, hi = np.maximum(self.lower, reference-bound), np.minimum(self.upper, reference+bound)
        if np.any(lo >= hi):
            raise ValueError('No legal local joint interval')
        initial = np.clip(reference, lo+1e-12, hi-1e-12)
        def residual(q):
            pred = self.sim.fk(q)
            rot = Rotation.from_matrix(desired[:3, :3].T @ pred[:3, :3]).as_rotvec()
            return np.r_[pred[:3, 3]-desired[:3, 3], rotation_weight*rot, joint_regularization*(q-reference)]
        result = least_squares(residual, initial, bounds=(lo, hi), max_nfev=150,
                               ftol=1e-11, xtol=1e-11, gtol=1e-11)
        pred = self.sim.fk(result.x)
        pos_mm = float(np.linalg.norm(pred[:3, 3]-desired[:3, 3])*1000)
        rot_deg = float((Rotation.from_matrix(desired[:3, :3]).inv()*Rotation.from_matrix(pred[:3, :3])).magnitude()*180/np.pi)
        return dict(q=result.x, real_pose=self.real.fk(result.x), solver_success=bool(result.success), position_error_mm=pos_mm,
                    rotation_error_deg=rot_deg, max_joint_delta_deg=float(np.rad2deg(np.abs(result.x-reference)).max()),
                    accepted=bool(result.success and pos_mm < .75 and rot_deg < .5), nfev=result.nfev)

    @staticmethod
    def physical_delta(measured_real_pose, target_real_pose):
        return dict(translation_mm=float(np.linalg.norm(target_real_pose[:3, 3]-measured_real_pose[:3, 3])*1000),
                    rotation_deg=float((Rotation.from_matrix(measured_real_pose[:3, :3]).inv()*Rotation.from_matrix(target_real_pose[:3, :3])).magnitude()*180/np.pi))
