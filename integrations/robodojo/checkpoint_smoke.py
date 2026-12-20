"""Offline real-checkpoint inference; no service socket or robot execution."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ['HF_HUB_OFFLINE'] = '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / 'RoboDojo'))
import h5py
import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf
from XPolicyLab.utils.process_data import decode_image_bit
from openwam.dataloader.robodojo import read_calibrated_eef20
from openwam.dataloader.robodojo_contract import arx_x5_calibration
from openwam.dataloader.transforms.multiview import format_prompt_for_inference
from openwam.deploy.server import build_server_from_config
from benchmarks.real_robot.maniskill_split_placement import place_architecture


def main(args):
    if args.output.exists():
        raise FileExistsError('Use a fresh offline inference destination')
    args.output.mkdir(parents=True)
    acceptance = json.loads((ROOT / 'outputs/robodojo_setup/checkpoint_download_acceptance.json').read_text())
    checkpoint = ROOT / 'assets/OpenWAM-Alpha-Sim-RoboDojo'
    deploy = OmegaConf.load(ROOT / 'configs/deploy.yaml')
    deploy.optimization.compile.enabled = False
    deploy.optimization.dit_cache.enabled = False
    deploy.optimization.decode_video = False
    deploy.inference.denoise_steps = 10
    deploy.inference.inference_horizon = 32
    OmegaConf.update(deploy, 'inference.cfg_scale', 1.0)
    print('Loading verified checkpoint on CPU', flush=True)
    model = build_server_from_config(deploy, str(checkpoint), device='cpu',
                                     ckpt_name='checkpoint_step_60000.safetensors')
    # Recheck after CPU loading; preserve other users' GPU jobs.
    if torch.cuda.device_count() != 2:
        raise ValueError('Expose policy/text GPUs through CUDA_VISIBLE_DEVICES')
    free = [torch.cuda.mem_get_info(i)[0] / 2**30 for i in range(2)]
    if free[0] < 18 or free[1] < 12:
        raise RuntimeError(f'GPU availability changed during loading: {free}')
    placement = place_architecture(model.engine.architecture)
    model._init_policy()
    with h5py.File(args.episode, 'r') as source:
        cameras = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
        images = [Image.fromarray(decode_image_bit(source[f'vision/{camera}/colors'][0])) for camera in cameras]
        state = read_calibrated_eef20(source, arx_x5_calibration(), 0, 1)[0]
        task = source['instruction'][()].decode()
    payload = dict(images=dict(zip(('head_camera', 'left_wrist_camera', 'right_wrist_camera'), images)),
                   state=state, prompt=format_prompt_for_inference(task))
    for camera, image in zip(cameras, images):
        image.save(args.output / f'{camera}.png')
    np.save(args.output / 'raw_base_eef20.npy', state)
    durations, chunks = [], []
    for repeat in range(2):
        model.reset()
        obs = model._obs_preprocessor.preprocess(payload)
        obs['image'].save(args.output / 'model_canvas.png')
        conditions = model._policy._build_conditions(obs)
        conditions['seed'] = 42
        start = time.perf_counter()
        with torch.inference_mode():
            chunk = np.asarray(model.engine.generate(conditions)['actions'])
        durations.append(time.perf_counter() - start)
        if chunk.shape != (32, 20) or not np.isfinite(chunk).all():
            raise ValueError(f'Invalid generated native EEF20 chunk: {chunk.shape}')
        chunks.append(chunk)
        np.save(args.output / f'actions_{repeat}.npy', chunk)
        print('Generated', repeat, chunk.shape, durations[-1], flush=True)
    result = dict(checkpoint_sha256=acceptance['checkpoint']['verified_sha256'],
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), placement=placement,
                  denoise_steps=10, cfg_scale=1, seed=42, compile=False, dit_cache=False,
                  action_shape=list(chunks[0].shape), finite=True,
                  repeat_max_abs=float(np.max(np.abs(chunks[0] - chunks[1]))), durations_seconds=durations,
                  scope='one real source observation; no simulator execution, training, or success-rate test')
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
