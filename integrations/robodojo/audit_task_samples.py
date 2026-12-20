"""Inspect one pinned source episode per released task through mirror ranges.

This is a schema/instruction sample audit, not full-file verification or labels.
Complete local downloads are reused; remote files are not saved as another corpus.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path

from mirror_network import configure_direct_mirror
configure_direct_mirror()

import h5py
from huggingface_hub import HfFileSystem
import numpy as np


def sample(item, root, manifest):
    local = root / item['path']
    downloaded = bool(item.get('verified_sha256') == item.get('lfs', {}).get('oid')
                      and local.is_file() and local.stat().st_size == item['size'])
    remote_path = f"datasets/{manifest['repo']}@{manifest['revision']}/{item['path']}"
    stream = local.open('rb') if downloaded else HfFileSystem(endpoint='https://hf-mirror.com').open(
        remote_path, 'rb', block_size=8 * 1024 * 1024)
    with stream, h5py.File(stream, 'r') as source:
        instruction = source['instruction'][()]
        if isinstance(instruction, bytes):
            instruction = instruction.decode('utf-8')
        cameras = {}
        length = len(source['state/left_ee_poses'])
        for arm in ('left', 'right'):
            assert source[f'state/{arm}_ee_poses'].shape == (length, 7)
            assert source[f'state/{arm}_ee_joint_states'].shape == (length, 1)
            assert source[f'action/{arm}_ee_poses'].shape == (length, 7)
            pose = source[f'state/{arm}_ee_poses'][0]
            assert np.isfinite(pose).all() and abs(np.linalg.norm(pose[3:]) - 1) < .01
        for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            group = source[f'vision/{camera}']
            assert len(group['colors']) == length
            assert group['extrinsic_matrix'].shape == (length, 4, 4)
            assert group['intrinsic_matrix'].shape == (3, 3)
            cameras[camera] = dict(shape=group['shape'][:].tolist(),
                                   first_jpeg_marker_rgb=b'XPL-RGB1' in bytes(group['colors'][0]))
        return dict(task=Path(item['path']).parts[2], path=item['path'],
                    revision=manifest['revision'], expected_file_sha256=item['lfs']['oid'],
                    reused_verified_download=downloaded, remote_full_content_hash_verified=False,
                    frames=length, instruction=str(instruction), cameras=cameras,
                    top_level_groups=list(source.keys()),
                    source_state_fields=list(source['state'].keys()),
                    accepted_for_training=False,
                    scope='One episode schema and first image per camera; not full-task or annotation acceptance.')


def main(args):
    manifest = json.loads((args.data_root / 'download_manifest.json').read_text())
    selected = {}
    for item in sorted(manifest['files'], key=lambda v: v['path']):
        if item['path'].endswith('.hdf5'):
            selected.setdefault(Path(item['path']).parts[2], item)
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(sample, item, args.data_root, manifest): task for task, item in selected.items()}
        for job in as_completed(jobs):
            task = jobs[job]
            try:
                result = job.result()
            except Exception as exc:
                result = dict(task=task, error_type=type(exc).__name__, accepted_for_training=False)
            (args.output / f'{task}.json').write_text(json.dumps(result, indent=2) + '\n')
            results.append(result)
            print(task, result.get('error_type', 'sample schema passed'), flush=True)
    report = dict(revision=manifest['revision'], expected_tasks=len(selected),
                  sampled_tasks=sum('error_type' not in v for v in results),
                  failed_tasks=[v for v in results if 'error_type' in v],
                  scope='One source episode per task; no labels or full-corpus readiness claim.')
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('datasets/robodojo'))
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
