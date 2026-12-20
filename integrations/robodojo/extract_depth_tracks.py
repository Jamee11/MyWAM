"""Range-read aligned official depth and derive observed masked surface clouds.

Only this episode's auxiliary depth is read; the selected full corpus stays RGB
HDF5. Native per-frame caches are reusable after an interrupted range read.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from mirror_network import configure_direct_mirror
configure_direct_mirror()
import h5py
from huggingface_hub import HfFileSystem
import numpy as np
from geometry import masked_depth_points

REVISION = '1127bda94f172d757386945af3eb3a6754d1a4e6'


def main(args):
    tracks = json.loads((args.tracks / 'tracks.json').read_text())
    digest = hashlib.sha256()
    with args.episode.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != tracks['source_sha256']:
        raise ValueError('Tracking/source mismatch')
    args.output.mkdir(parents=True, exist_ok=True)
    provenance_path = args.output / 'provenance.json'
    remote_path = f'datasets/RoboDojo-Benchmark/RoboDojo@{REVISION}/data/RoboDojo_depth/{args.episode.parents[2].name}/{args.episode.parents[1].name}/data/{args.episode.name}'
    provenance = dict(revision=REVISION, remote_path=remote_path, source_sha256=digest.hexdigest(),
                      tracks_sha256=hashlib.sha256((args.tracks / 'tracks.json').read_bytes()).hexdigest(),
                      depth_unit='uint16 image-plane millimeters', full_remote_hdf5_hash_verified=False,
                      scope='observed surface clouds; no center/orientation/contact truth', accepted_for_training=False)
    if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
        raise ValueError('Existing cache has different provenance')
    provenance_path.write_text(json.dumps(provenance, indent=2) + '\n')
    fs = HfFileSystem(endpoint='https://hf-mirror.com')
    records = []
    with fs.open(remote_path, 'rb', block_size=8 * 1024 * 1024) as remote, \
         h5py.File(remote, 'r') as depth_source, h5py.File(args.episode, 'r') as rgb:
        for arm in ('left', 'right'):
            key = f'state/{arm}_ee_poses'
            if not np.array_equal(depth_source[key][:], rgb[key][:]):
                raise ValueError('Depth release EE timeline differs')
        for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            group = depth_source[f'vision/{camera}']
            original = rgb[f'vision/{camera}']
            if not np.array_equal(group['extrinsic_matrix'][:], original['extrinsic_matrix'][:]):
                raise ValueError('Depth calibration timeline differs')
            if not np.array_equal(group['intrinsic_matrix'][:], original['intrinsic_matrix'][:]):
                raise ValueError('Depth intrinsics differ')
            length = len(original['colors'])
            for index in (0, length - 1):
                if bytes(group['colors'][index]) != bytes(original['colors'][index]):
                    raise ValueError('Depth/RGB first or last JPEG differs')
            if len(group['approximate_depths']) != length:
                raise ValueError('Depth/RGB length differs')
            for frame in range(length):
                cache = args.output / f'{camera}_{frame:04d}_depth.npy'
                if not cache.exists():
                    depth = group['approximate_depths'][frame]
                    temporary = cache.with_suffix('.tmp')
                    with temporary.open('wb') as stream:
                        np.save(stream, depth)
                    temporary.replace(cache)
                depth = np.load(cache, allow_pickle=False)
                with np.load(args.tracks / f'{camera}_{frame:04d}.npz', allow_pickle=False) as track:
                    points = {}
                    for obj_id, mask in zip(track['object_ids'], track['masks']):
                        points[str(int(obj_id))] = masked_depth_points(
                            depth, mask, original['intrinsic_matrix'][:], original['extrinsic_matrix'][frame])
                    np.savez_compressed(args.output / f'{camera}_{frame:04d}_clouds.npz', **points)
                    records.append(dict(camera=camera, frame=frame, points={k: len(v) for k, v in points.items()},
                                        depth_sha256=hashlib.sha256(cache.read_bytes()).hexdigest()))
                if frame % 25 == 0:
                    print(camera, frame, records[-1]['points'], flush=True)
    (args.output / 'frames.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', required=True, type=Path)
    parser.add_argument('--tracks', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    main(parser.parse_args())
