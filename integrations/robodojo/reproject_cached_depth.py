"""Recompute observed clouds for revised masks using verified local depth cache.

Preserves the original extraction and its limited remote-source provenance.
No network access, inferred object centers or accepted training labels.
"""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from geometry import masked_depth_points


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main(args):
    tracks = json.loads((args.tracks / 'tracks.json').read_text())
    cache_provenance = json.loads((args.depth_cache / 'provenance.json').read_text())
    source_sha = sha(args.episode)
    if source_sha != tracks['source_sha256'] or source_sha != cache_provenance['source_sha256']:
        raise ValueError('Source, tracks and depth cache differ')
    if args.output.exists():
        raise FileExistsError('Use a fresh cloud destination')
    cache_records = {(v['camera'], v['frame']): v for v in
                     json.loads((args.depth_cache / 'frames.json').read_text())}
    args.output.mkdir(parents=True)
    records = []
    with h5py.File(args.episode, 'r') as source:
        for camera, frame in sorted({(v['camera'], v['frame']) for v in tracks['records']}):
            depth_path = args.depth_cache / f'{camera}_{frame:04d}_depth.npy'
            if sha(depth_path) != cache_records[camera, frame]['depth_sha256']:
                raise ValueError('Cached depth content changed')
            depth = np.load(depth_path, allow_pickle=False)
            group = source[f'vision/{camera}']
            track_path = args.tracks / f'{camera}_{frame:04d}.npz'
            with np.load(track_path, allow_pickle=False) as track:
                points = {str(int(identity)): masked_depth_points(
                    depth, mask, group['intrinsic_matrix'][:], group['extrinsic_matrix'][frame])
                    for identity, mask in zip(track['object_ids'], track['masks'])}
            np.savez_compressed(args.output / f'{camera}_{frame:04d}_clouds.npz', **points)
            records.append(dict(camera=camera, frame=frame,
                                points={key: len(value) for key, value in points.items()},
                                depth_sha256=cache_records[camera, frame]['depth_sha256'],
                                mask_sha256=sha(track_path)))
            if frame % 25 == 0:
                print(camera, frame, records[-1]['points'], flush=True)
    provenance = dict(cache_provenance, tracks_sha256=sha(args.tracks / 'tracks.json'),
                      parent_cache=str(args.depth_cache.resolve()),
                      parent_cache_provenance_sha256=sha(args.depth_cache / 'provenance.json'),
                      parent_cache_frames_sha256=sha(args.depth_cache / 'frames.json'),
                      scope='observed surfaces recomputed from revised masks and hash-checked cached depth',
                      accepted_for_training=False)
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    (args.output / 'frames.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('episode', 'tracks', 'depth-cache', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    main(parser.parse_args())
