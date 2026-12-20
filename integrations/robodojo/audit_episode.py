"""Inspect a downloaded episode using the pinned official RGB decoder."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'RoboDojo'))
from XPolicyLab.utils.process_data import decode_image_bit


def audit(path, output):
    output.mkdir(parents=True, exist_ok=True)
    result = dict(source=str(path.resolve()), datasets={}, alignment={}, cameras={})
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    result['sha256'] = digest.hexdigest()
    with h5py.File(path) as file:
        def inventory(key, value):
            if isinstance(value, h5py.Dataset):
                result['datasets'][key] = dict(shape=list(value.shape), dtype=str(value.dtype))
        file.visititems(inventory)
        result['instruction'] = file['instruction'][()].decode()
        result['frequency'] = int(file['additional_info/frequency'][()])
        result['attributes'] = {key: str(value) for key, value in file.attrs.items()}
        for arm in ('left', 'right'):
            for field in ('arm_joint_states', 'ee_joint_states', 'ee_poses'):
                key = f'{arm}_{field}'
                state = file['state/' + key][:]
                action = file['action/' + key][:]
                result['alignment'][key] = dict(
                    next_frame_max_abs=float(np.max(np.abs(action[:-1] - state[1:]))),
                    final_padding_max_abs=float(np.max(np.abs(action[-1] - state[-1]))))
        for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            group = file['vision/' + camera]
            frames = group['colors']
            markers = sum(b'XPL-RGB1' in bytes(frame) for frame in frames)
            result['cameras'][camera] = dict(frames=len(frames), rgb_marked_frames=markers)
            for index in sorted({0, len(frames) // 2, len(frames) - 1}):
                rgb = decode_image_bit(frames[index])
                assert tuple(rgb.shape) == tuple(group['shape'][:])
                Image.fromarray(rgb).save(output / f'{camera}_{index:04d}.png')
    result['annotation_status'] = 'object pose, identity, contact and bbox labels absent; reconstruction required'
    (output / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'datasets'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    audit(args.episode, args.output)
