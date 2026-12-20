"""Immutable snapshots for the installed Piper SDK's mutable feedback caches.

No hardware imports or writes. Locks protect each message copy; CAN packets
still arrive separately, so callers must validate joint/pose consistency.
"""
import copy
import time


def validate_health(state, now, timeout_s=1.):
    """Allow normal contact/lag; retain real controller faults and lost feedback."""
    ages = [now-stamp for stamp in state['stamps'] + [state['gripper_stamp']]]
    if any(not 0 <= age < timeout_s for age in ages):
        raise RuntimeError('CAN/gripper feedback stale beyond configured timeout')
    if state['status']['arm_status'] or state['status']['err_code']:
        raise RuntimeError('Controller fault: ' + str(state['status']))
    if not all(state['enabled']):
        raise RuntimeError('Arm is not fully enabled; this client never enables motors')
    if state['gripper_status'] & 63:
        raise RuntimeError('Gripper reports hardware fault')
    return max(ages)


def snapshot(arm):
    def frozen(name):
        prefix = '_C_PiperInterface__' + name
        with getattr(arm, prefix + '_mtx'):
            return copy.deepcopy(getattr(arm, prefix))

    j = frozen('arm_joint_msgs')
    p = frozen('arm_end_pose')
    s = frozen('arm_status')
    low = frozen('arm_motor_info_low_spd')
    grip = frozen('arm_gripper_msgs')
    return dict(
        joints_deg=[getattr(j.joint_state, 'joint_' + str(i))/1000 for i in range(1, 7)],
        pose_mm_deg=[getattr(p.end_pose, k)/1000 for k in ('X_axis', 'Y_axis', 'Z_axis', 'RX_axis', 'RY_axis', 'RZ_axis')],
        stamps=[j.time_stamp, p.time_stamp, s.time_stamp, low.time_stamp],
        enabled=[bool(getattr(low, 'motor_' + str(i)).foc_status.driver_enable_status) for i in range(1, 7)],
        status={k: int(getattr(s.arm_status, k)) for k in ('ctrl_mode', 'arm_status', 'mode_feed', 'motion_status', 'err_code')},
        gripper_mm=float(grip.gripper_state.grippers_angle/1000),
        gripper_effort=float(grip.gripper_state.grippers_effort/1000),
        gripper_stamp=grip.time_stamp,
        gripper_status=int(grip.gripper_state.status_code))


def coherent_sample(read, check, on_reject, max_wait_s=.025, clock=time.monotonic, sleep=time.sleep):
    """Retry transient packet mixtures, never substitute or extrapolate state.

    check must raise immediately for stale/fault feedback and return reasons
    only for joint/pose inconsistency. No caller can send commands while this
    function waits. Persistent disagreement still terminates the operation.
    """
    deadline = clock() + max_wait_s
    while True:
        states = read()
        reasons = check(states)
        if not reasons:
            return states
        on_reject(states, reasons)
        if clock() >= deadline:
            raise RuntimeError('Measured pose disagrees with real URDF after feedback resampling: ' + str(reasons))
        sleep(min(.002, max(0., deadline-clock())))
