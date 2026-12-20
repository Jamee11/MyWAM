"""Packet-mixing recovery must not mask stale feedback or persistent errors."""
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'benchmarks/real_robot/piper/client_repo/inference'))
from feedback_snapshot import snapshot, coherent_sample, validate_health


def test_snapshot_remains_unchanged_when_sdk_updates():
    arm = NS()
    messages = dict(
        arm_joint_msgs=NS(time_stamp=1., joint_state=NS(**{f'joint_{i}': i*1000 for i in range(1, 7)})),
        arm_end_pose=NS(time_stamp=1., end_pose=NS(**{k: 1000 for k in ('X_axis','Y_axis','Z_axis','RX_axis','RY_axis','RZ_axis')})),
        arm_status=NS(time_stamp=1., arm_status=NS(ctrl_mode=1, arm_status=0, mode_feed=1, motion_status=0, err_code=0)),
        arm_motor_info_low_spd=NS(time_stamp=1., **{f'motor_{i}': NS(foc_status=NS(driver_enable_status=True)) for i in range(1, 7)}),
        arm_gripper_msgs=NS(time_stamp=1., gripper_state=NS(grippers_angle=60000, grippers_effort=100, status_code=0)))
    for key, value in messages.items():
        setattr(arm, '_C_PiperInterface__'+key, value)
        setattr(arm, '_C_PiperInterface__'+key+'_mtx', threading.Lock())
    result = snapshot(arm)
    messages['arm_joint_msgs'].joint_state.joint_1 = 90000
    messages['arm_gripper_msgs'].gripper_state.grippers_angle = 0
    assert result['joints_deg'] == [1,2,3,4,5,6]
    assert result['gripper_mm'] == 60


def test_mixed_packet_is_retried_without_replacing_measurement():
    bad, good = {'q': 1, 'pose': 2}, {'q': 3, 'pose': 3}
    samples = iter([bad, good]); rejected = []
    result = coherent_sample(lambda: next(samples), lambda x: {} if x['q']==x['pose'] else {'mixed': True},
                             lambda *x: rejected.append(x), sleep=lambda _: None)
    assert result is good
    assert rejected == [(bad, {'mixed': True})]


def test_persistent_mismatch_still_stops():
    now = [0.]
    def sleep(dt): now[0] += dt
    with pytest.raises(RuntimeError, match='after feedback resampling'):
        coherent_sample(lambda: {}, lambda _: {'left': 'mismatch'}, lambda *_: None,
                        max_wait_s=.01, clock=lambda: now[0], sleep=sleep)
    assert now[0] <= .010001


def test_fault_is_not_retried():
    def check(_): raise RuntimeError('Stale CAN feedback')
    with pytest.raises(RuntimeError, match='Stale CAN'):
        coherent_sample(lambda: {}, check, lambda *_: pytest.fail('fault must stop immediately'))


def health_sample():
    return dict(stamps=[9.4]*4, gripper_stamp=9.4, gripper_status=64,
                enabled=[True]*6, status=dict(arm_status=0,err_code=0),
                gripper_mm=63.5,gripper_effort=.8)


def test_contact_effort_and_short_feedback_delay_do_not_abort():
    state=health_sample()
    assert validate_health(state,10.) == pytest.approx(.6)
    state['gripper_mm']=2.;state['gripper_effort']=-.8
    assert validate_health(state,10.) == pytest.approx(.6)


@pytest.mark.parametrize('fault',['stale','controller','gripper','disabled'])
def test_hardware_fault_or_long_feedback_loss_still_stops(fault):
    state=health_sample()
    if fault=='stale':state['stamps'][0]=8.9
    if fault=='controller':state['status']['err_code']=1
    if fault=='gripper':state['gripper_status']=65
    if fault=='disabled':state['enabled'][0]=False
    with pytest.raises(RuntimeError):validate_health(state,10.)
