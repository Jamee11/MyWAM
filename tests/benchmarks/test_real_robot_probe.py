"""Read-only observer boundary and geometry; no ROS or hardware required."""
import sys
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest

from benchmarks.real_robot import infer_openwam_probe as probe


def test_observer_only_subscribes_and_never_creates_control_interfaces(monkeypatch):
    class Node:
        def __init__(self, name):
            self.topics = []

        def create_subscription(self, kind, topic, callback, qos):
            self.topics.append(topic)
            return object()

        def create_publisher(self, *args, **kwargs):
            raise AssertionError('Observer must not create any publisher')

        def create_client(self, *args, **kwargs):
            raise AssertionError('Observer must not create any service client')

    for name, attrs in {
        'rclpy.node': {'Node': Node},
        'rclpy.qos': {'qos_profile_sensor_data': object()},
        'sensor_msgs.msg': {'CompressedImage': NS, 'JointState': NS},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    node = probe.build_observer(None, None, NS(front_topic='/front', wrist_topic='/wrist', joint_topic='/joint'))
    assert node.topics == ['/front', '/wrist', '/joint']
    assert not hasattr(node, 'reset') and not hasattr(node, 'hold')
    assert not hasattr(node, 'execute_chunk') and not hasattr(node, 'solve_ik')


def test_fk_removes_mobile_base_and_applies_site_transform():
    base = np.eye(4)
    base[:3, 3] = [.21, -.002, .77]
    arm_tcp = np.eye(4)
    arm_tcp[:3, 3] = [.6, .02, .13]
    site = np.eye(4)
    site[:3, 3] = [.01, -.02, .03]
    model = NS(link_map={'arm': 'arm', 'tcp': 'tcp'},
               link_fk=lambda cfg: {'arm': base, 'tcp': base @ arm_tcp})
    settings = NS(ARM_BASE_FRAME='arm', TCP_FRAME='tcp', T_MODEL_FROM_ARM_BASE=site)
    msg = NS(name=list(reversed(probe.JOINTS)), position=list(reversed(range(7))))
    state, q = probe.state_from_joint(model, msg, settings, .4)
    np.testing.assert_allclose(q, np.arange(7))
    np.testing.assert_allclose(state, [.61, 0., .16, 1., 0., 0., 0., 1., 0., .4], atol=1e-12)


def test_response_identity_rejects_wrong_checkpoint_or_stale_request():
    result = dict(request_id='fresh', checkpoint_sha256=probe.EXPECTED_SHA,
                  policy='sidecar', contract={'schema': probe.SCHEMA}, actions=np.zeros((32, 10)).tolist())
    assert probe.validate_response(result, 'fresh', probe.EXPECTED_SHA).shape == (32, 10)
    with pytest.raises(ValueError, match='identity'):
        probe.validate_response(result, 'old', probe.EXPECTED_SHA)
    with pytest.raises(ValueError, match='identity'):
        probe.validate_response(result, 'fresh', 'different-checkpoint')
