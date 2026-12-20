"""Exercise the pinned official XPolicyLab adapter on real recorded observations.

Uses its vendored batch-capable OpenWAM, with independent CPU-load/T5 placement.
No server sockets, simulator commands or shared source modifications.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

os.environ['HF_HUB_OFFLINE'] = '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VENDOR = HERE / 'RoboDojo/XPolicyLab/policy/OpenWAM/OpenWAM'
sys.path[:0] = [str(VENDOR), str(HERE / 'RoboDojo'), str(ROOT)]

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from XPolicyLab.policy.OpenWAM.model import Model
from XPolicyLab.utils.process_data import decode_image_bit
import openwam.deploy.server as server_module
# Vendor also has a `benchmarks` package; load the existing helper by its exact
# path so importing it cannot select a different package or OpenWAM source.
_split_spec = importlib.util.spec_from_file_location(
    'robodojo_split_placement', ROOT / 'benchmarks/real_robot/maniskill_split_placement.py')
_split_module = importlib.util.module_from_spec(_split_spec)
_split_spec.loader.exec_module(_split_module)
place_architecture = _split_module.place_architecture


def load_official_policy():
    placement = {}
    original = server_module.build_server_from_config

    def split_build(config, *args, **kwargs):
        OmegaConf.update(config, 'inference.denoise_steps', 10)
        OmegaConf.update(config, 'inference.cfg_scale', 1.0)
        kwargs['device'] = 'cpu'
        server = original(config, *args, **kwargs)
        if torch.cuda.device_count() != 2:
            raise ValueError('Expose policy/text GPUs with CUDA_VISIBLE_DEVICES')
        free = [torch.cuda.mem_get_info(i)[0] / 2**30 for i in range(2)]
        if free[0] < 18 or free[1] < 12:
            raise RuntimeError(f'Insufficient current policy/text GPU capacity: {free}')
        placement.update(place_architecture(server.engine.architecture))
        return server

    config = dict(env_cfg_type='arx_x5', action_type='ee', device='cpu',
                  openwam_root=str(VENDOR), ckpt_dir=str(ROOT / 'assets/OpenWAM-Alpha-Sim-RoboDojo'),
                  allow_dummy_policy=False, replan_steps=32)
    with patch.object(server_module, 'build_server_from_config', side_effect=split_build):
        policy = Model(config)
    return policy, placement


def main(args):
    if args.output.exists():
        raise FileExistsError('Use a fresh official-adapter result destination')
    args.output.mkdir(parents=True)
    print('Loading pinned official adapter and verified checkpoint', flush=True)
    policy, placement = load_official_policy()
    with h5py.File(args.episode, 'r') as source:
        obs = dict(instruction=source['instruction'][()].decode(), vision={}, state={})
        for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            obs['vision'][camera] = dict(color=decode_image_bit(source[f'vision/{camera}/colors'][0]))
        for arm in ('left', 'right'):
            obs['state'][f'{arm}_ee_pose'] = source[f'state/{arm}_ee_poses'][0]
            obs['state'][f'{arm}_ee_joint_state'] = source[f'state/{arm}_ee_joint_states'][0]
    chunks, durations = [], []
    for repeat in range(2):
        policy.reset()
        policy.update_obs(obs)
        start = time.perf_counter()
        with torch.inference_mode():
            actions = policy.get_action()
        durations.append(time.perf_counter() - start)
        assert len(actions) == 32
        for action in actions:
            for arm in ('left', 'right'):
                pose, grip = action[f'{arm}_ee_pose'], action[f'{arm}_ee_joint_state']
                assert pose.shape == (7,) and np.isfinite(pose).all()
                assert abs(np.linalg.norm(pose[3:]) - 1) < 1e-5
                assert np.isfinite(grip).all() and np.all((grip >= 0) & (grip <= 1))
        native = np.array([np.r_[a['left_ee_pose'], a['left_ee_joint_state'],
                                 a['right_ee_pose'], a['right_ee_joint_state']] for a in actions])
        chunks.append(native)
        np.save(args.output / f'native_actions_{repeat}.npy', native)
        roundtrip = np.stack([policy._state_to_eef20(action) for action in actions])
        np.save(args.output / f'base_eef20_roundtrip_{repeat}.npy', roundtrip)
        print('Official adapter generated', repeat, native.shape, durations[-1], flush=True)
    result = dict(vendored_openwam=str(VENDOR), placement=placement,
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  native_action_shape=list(chunks[0].shape), finite=True,
                  native_quaternions_unit=True, grippers_in_range=True,
                  repeat_max_abs=float(np.abs(chunks[0]-chunks[1]).max()),
                  durations_seconds=durations, denoise_steps=10, cfg_scale=1,
                  allow_dummy_policy=False, batch_size=1,
                  scope='Actual pinned official adapter on one recorded observation; no simulator/robot execution or SR result.')
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
