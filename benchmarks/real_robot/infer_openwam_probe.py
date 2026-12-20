#!/usr/bin/env python3
"""Subscribe to observations and request predictions; never command the robot.

Place next to the working clean client and convert.py on the robot host.
--health-only and --replay require neither ROS nor the robot workspace.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid

import numpy as np
import requests

EXPECTED_SHA = '2ea5fdb5b9678cd8cbf3db1376b7cc9a1abf055b7dfbb74f26b3c274b01a85e7'
SCHEMA = 'openwam.maniskill.absolute_eef10.v1'
JOINTS = [f'mk1000_fr3_joint{i}' for i in range(1, 8)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_client(path):
    path = Path(path).resolve(strict=True)
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('openwam_site_settings', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # Import configuration; do not call main/build_node.
    for name in ('ARM_BASE_FRAME', 'TCP_FRAME', 'T_MODEL_FROM_ARM_BASE'):
        if not hasattr(module, name):
            raise ValueError(f'{path.name} lacks {name}; select the working clean client')
    matrix = np.asarray(module.T_MODEL_FROM_ARM_BASE, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)):
        raise ValueError('Invalid site model/base transform')
    return module


def state_from_joint(model, message, settings, gripper):
    named = dict(zip(message.name, message.position))
    q = np.asarray([named[name] for name in JOINTS], dtype=float)
    if not np.isfinite(q).all():
        raise ValueError('Invalid joint feedback')
    poses = model.link_fk(cfg=dict(zip(JOINTS, q)))
    root_base = poses[model.link_map[settings.ARM_BASE_FRAME]]
    root_tcp = poses[model.link_map[settings.TCP_FRAME]]
    tcp = np.asarray(settings.T_MODEL_FROM_ARM_BASE) @ np.linalg.inv(root_base) @ root_tcp
    return np.r_[tcp[:3, 3], tcp[:3, 0], tcp[:3, 1], gripper], q


def stamp_seconds(message):
    stamp = message.header.stamp
    return float(stamp.sec) + float(stamp.nanosec) / 1e9


def build_observer(settings, model, args):
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, JointState

    class Observer(Node):
        def __init__(self):
            super().__init__('openwam_observation_probe')
            self.lock = threading.Lock()
            self.messages = {}
            self.subscriptions_kept = []
            for key, kind, topic in (
                ('front', CompressedImage, args.front_topic),
                ('wrist', CompressedImage, args.wrist_topic),
                ('joint', JointState, args.joint_topic),
            ):
                self.subscriptions_kept.append(self.create_subscription(
                    kind, topic, lambda msg, key=key: self.receive(key, msg), qos_profile_sensor_data))

        def receive(self, key, message):
            with self.lock:
                self.messages[key] = (message, time.monotonic())

        def capture(self, after):
            deadline = time.monotonic() + 10
            reason = 'waiting for all three sensor streams'
            while time.monotonic() < deadline:
                with self.lock:
                    bundle = dict(self.messages)
                now = time.monotonic()
                if len(bundle) == 3:
                    received = [bundle[key][1] for key in ('front', 'wrist', 'joint')]
                    stamps = [stamp_seconds(bundle[key][0]) for key in ('front', 'wrist', 'joint')]
                    reason = 'waiting for fresh frames and joint feedback after capture trigger'
                    if min(received) >= after and now - min(received) <= args.max_age:
                        reason = 'sensor receipt/header timestamps exceed --max-skew'
                        valid_stamps = all(value > 0 for value in stamps)
                        if (max(received) - min(received) <= args.max_skew
                                and (not valid_stamps or max(stamps) - min(stamps) <= args.max_skew)):
                            state, q = state_from_joint(model, bundle['joint'][0], settings, args.gripper_state)
                            return state, [bytes(bundle[key][0].data) for key in ('front', 'wrist')], {
                                'joint_names': JOINTS, 'joint_positions': q.tolist(),
                                'sensor_header_seconds': dict(zip(('front', 'wrist', 'joint'), stamps)),
                                'header_skew_checked': valid_stamps,
                                'receipt_age_seconds': dict(zip(('front', 'wrist', 'joint'), [now-v for v in received])),
                                'receipt_skew_seconds': max(received)-min(received),
                                'note': 'Receipt freshness/header skew do not prove hardware exposure synchronization.',
                            }
                time.sleep(.01)
            raise RuntimeError(f'No observation captured: {reason}')

    return Observer()


def validate_response(result, request_id, expected_sha):
    if (result.get('request_id') != request_id or result.get('checkpoint_sha256') != expected_sha
            or result.get('policy') != 'sidecar' or result.get('contract', {}).get('schema') != SCHEMA):
        raise ValueError('Response model identity or request ID mismatch')
    actions = np.asarray(result['actions'], dtype=float)
    if actions.shape != (32, 10) or not np.isfinite(actions).all():
        raise ValueError('Expected finite 32x10 actions')
    return actions


def predict(session, base, state, images, task, gripper_source, label, output, expected_sha, observation):
    from PIL import Image

    nonce = uuid.uuid4().hex
    directory = output / (time.strftime('%Y%m%dT%H%M%SZ_', time.gmtime()) + nonce)
    directory.mkdir(parents=True, mode=0o700)
    query = dict(schema=SCHEMA, task_description=task, state=np.asarray(state).tolist(),
                 gripper_state_source=gripper_source, exp_id='real_openwam_observe_only_20261109', request_id=nonce)
    raw_query = json.dumps(query).encode()
    (directory / 'request.json').write_bytes(raw_query)
    observation = dict(observation, label=label, robot_command_sent=False)
    (directory / 'observation.json').write_text(json.dumps(observation, indent=2)+'\n')
    for name, raw in zip(('front', 'wrist'), images):
        with Image.open(io.BytesIO(raw)) as image:
            suffix = '.jpg' if image.format == 'JPEG' else '.png' if image.format == 'PNG' else '.img'
        (directory / (name+suffix)).write_bytes(raw)
    response = session.post(base+'/api/inference', files={
        'json': ('query.json', raw_query, 'application/json'),
        'main_images': ('front.img', images[0], 'application/octet-stream'),
        'wrist_images': ('wrist.img', images[1], 'application/octet-stream'),
    }, timeout=(5, 120))
    (directory / 'response.json').write_bytes(response.content)
    response.raise_for_status()
    result = response.json()
    actions = validate_response(result, nonce, expected_sha)
    closed = np.flatnonzero(actions[:, 9] < .5)
    summary = dict(label=label, request_id=nonce, checkpoint_sha256=expected_sha,
                   state_xyz_m=query['state'][:3], first_target_xyz_m=actions[0, :3].tolist(),
                   last_target_xyz_m=actions[-1, :3].tolist(),
                   first_closed_index_0based=int(closed[0]) if len(closed) else None,
                   first_closed_xyz_m=actions[closed[0], :3].tolist() if len(closed) else None,
                   gripper_range=[float(actions[:, 9].min()), float(actions[:, 9].max())],
                   latency_ms=result['latency_ms'], record_dir=str(directory.resolve()),
                   robot_command_sent=False,
                   note='No closed point in this horizon is not a task failure; predictions are not executed.')
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--client', type=Path, help='Existing working clean-client file; imported without constructing its robot node')
    parser.add_argument('--api-url', default=os.environ.get('OPENWAM_API_URL'))
    parser.add_argument('--token-file', type=Path)
    parser.add_argument('--expect-sha', default=EXPECTED_SHA)
    parser.add_argument('--health-only', action='store_true')
    parser.add_argument('--replay', type=Path, help='Existing request.json/front/wrist record; no ROS needed')
    parser.add_argument('--task')
    parser.add_argument('--gripper-state', type=float)
    parser.add_argument('--gripper-source', choices=('command_estimate', 'measured'), default='command_estimate')
    parser.add_argument('--urdf', type=Path)
    parser.add_argument('--front-topic', help='Defaults to the selected client FRONT_CAMERA_TOPIC')
    parser.add_argument('--wrist-topic', default='/pc_arm/wrist_camera/color/image_raw/compressed')
    parser.add_argument('--joint-topic', default='/mk1000/joint_states')
    parser.add_argument('--max-age', type=float, default=1.)
    parser.add_argument('--max-skew', type=float, default=.25)
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--label', default='center')
    parser.add_argument('--output', type=Path, default=Path.home()/'openwam_probe_records')
    args = parser.parse_args()
    settings = load_client(args.client) if args.client else None
    args.front_topic = args.front_topic or getattr(
        settings, 'FRONT_CAMERA_TOPIC', '/pc_arm/front_camera/color/image_raw/compressed')
    base = (args.api_url or getattr(settings, 'API_URL', '')).rstrip('/')
    token = (args.token_file.read_text().strip() if args.token_file else
             os.environ.get('OPENWAM_API_TOKEN') or getattr(settings, 'API_TOKEN', ''))
    if not base or not token:
        parser.error('Provide API URL/token through --client, environment, or --api-url/--token-file')
    with requests.Session() as session:
        session.trust_env = False
        session.headers['Authorization'] = 'Bearer '+token
        response = session.get(base+'/health', timeout=(5, 15))
        response.raise_for_status()
        health = response.json()
        if health.get('checkpoint_sha256') != args.expect_sha or health.get('contract', {}).get('schema') != SCHEMA:
            raise ValueError('Health does not match the requested ManiSkill checkpoint/schema')
        print('READY:', health['checkpoint'], 'SHA:', health['checkpoint_sha256'], 'PID:', health['pid'], flush=True)
        if args.health_only:
            return
        if args.replay:
            query = json.loads((args.replay/'request.json').read_text())
            images = [next(args.replay.glob(name+'.*')).read_bytes() for name in ('front', 'wrist')]
            predict(session, base, query['state'], images, args.task or query['task_description'],
                    query['gripper_state_source'], args.label, args.output, args.expect_sha,
                    dict(mode='offline_replay', source=str(args.replay.resolve())))
            return
        if (settings is None or not args.task or args.gripper_state is None
                or not 0 <= args.gripper_state <= 1 or args.count < 1
                or args.max_age <= 0 or args.max_skew <= 0):
            parser.error('Live capture needs --client, --task and actual --gripper-state in [0,1]')
        urdf = args.urdf
        if urdf is None:
            if not os.environ.get('WORKDIR'):
                parser.error('Set WORKDIR as in the working client, or supply --urdf')
            urdf = Path(os.environ['WORKDIR'])/'src/robot/mr1000_description/urdf/robot_arm_only.urdf'
        from convert import FkArm
        import rclpy
        from rclpy.executors import SingleThreadedExecutor

        model = FkArm(str(urdf)).robot_model
        metadata = dict(mode='live_observe_only', client_file=str(args.client.resolve()),
                        client_sha256=sha(args.client), urdf=str(urdf.resolve()), urdf_sha256=sha(urdf),
                        arm_base=settings.ARM_BASE_FRAME, tcp_frame=settings.TCP_FRAME,
                        model_from_arm_base=np.asarray(settings.T_MODEL_FROM_ARM_BASE).tolist(),
                        configured_chunk_steps=getattr(settings, 'CHUNK_STEPS', None),
                        configured_action_dt=getattr(settings, 'ACTION_DT', None),
                        source_topics=dict(front=args.front_topic, wrist=args.wrist_topic, joint=args.joint_topic),
                        gripper_state_source=args.gripper_source)
        rclpy.init(args=[])
        node = build_observer(settings, model, args)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        thread = threading.Thread(target=executor.spin, daemon=True)
        thread.start()
        print('OBSERVE ONLY: no reset, IK, motion, gripper command, or hold command is created.', flush=True)
        print('Front camera topic:', args.front_topic, flush=True)
        try:
            for index in range(args.count):
                label = input(f'[{index+1}/{args.count}] Place object; enter layout label [{args.label}], or q to quit: ').strip()
                if label.lower() == 'q':
                    break
                state, images, timing = node.capture(time.monotonic())
                predict(session, base, state, images, args.task, args.gripper_source,
                        label or args.label, args.output, args.expect_sha, dict(metadata, **timing))
        except KeyboardInterrupt:
            print('Capture stopped; no robot command sent.')
        finally:
            executor.shutdown()
            thread.join(timeout=3)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
