"""Test calibrated SIFT correspondences inside same-ID mask proposals.

Outputs observed surface-point proposals, not object centers/orientations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'RoboDojo'))
from XPolicyLab.utils.process_data import decode_image_bit
from geometry import triangulate


def main(args):
    tracks = json.loads((args.tracks / 'tracks.json').read_text())
    if tracks['source'] != str(args.episode.resolve()):
        raise ValueError('Track/source path mismatch')
    digest = hashlib.sha256()
    with args.episode.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != tracks['source_sha256']:
        raise ValueError('Track/source hash mismatch')
    if args.output.exists():
        raise FileExistsError('Use a fresh reconstruction destination')
    args.output.mkdir(parents=True)
    sift = cv2.SIFT_create(nfeatures=1000, contrastThreshold=.01, sigma=1.2)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    records = []
    with h5py.File(args.episode, 'r') as source:
        for frame in args.frames:
            for wrist in ('cam_left_wrist', 'cam_right_wrist'):
                cameras = ('cam_head', wrist)
                images = [decode_image_bit(source[f'vision/{c}/colors'][frame]) for c in cameras]
                groups = [source[f'vision/{c}'] for c in cameras]
                intrinsics = [g['intrinsic_matrix'][:] for g in groups]
                transforms = [g['extrinsic_matrix'][frame] for g in groups]
                with np.load(args.tracks / f'cam_head_{frame:04d}.npz') as a, \
                     np.load(args.tracks / f'{wrist}_{frame:04d}.npz') as b:
                    for obj_id in sorted(set(a['object_ids']) & set(b['object_ids'])):
                        masks = [data['masks'][list(data['object_ids']).index(obj_id)] for data in (a, b)]
                        features = [sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY),
                                                         mask.astype(np.uint8) * 255)
                                    for image, mask in zip(images, masks)]
                        record = dict(frame=frame, cameras=cameras, object_id=int(obj_id),
                                      keypoints=[len(f[0]) for f in features], ratio_matches=0, points=[])
                        accepted = []
                        seen_correspondences = set()
                        if all(descriptor is not None for _, descriptor in features):
                            pairs = matcher.knnMatch(features[0][1], features[1][1], k=2)
                            for pair in pairs:
                                if len(pair) != 2 or pair[0].distance >= .75 * pair[1].distance:
                                    continue
                                match = pair[0]
                                record['ratio_matches'] += 1
                                pixels = [features[0][0][match.queryIdx].pt, features[1][0][match.trainIdx].pt]
                                correspondence = tuple(np.round(np.asarray(pixels).reshape(-1), 3))
                                if correspondence in seen_correspondences:
                                    continue
                                seen_correspondences.add(correspondence)
                                try:
                                    point, residual = triangulate(pixels, intrinsics, transforms,
                                                                  max_reprojection_px=2.)
                                except ValueError:
                                    continue
                                record['points'].append(dict(world_m=point.tolist(), pixels=pixels,
                                                             residual_px=residual.tolist()))
                                accepted.append(match)
                        if accepted:
                            rendered = cv2.drawMatches(
                                cv2.cvtColor(images[0], cv2.COLOR_RGB2BGR), features[0][0],
                                cv2.cvtColor(images[1], cv2.COLOR_RGB2BGR), features[1][0], accepted, None,
                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
                            cv2.imwrite(str(args.output / f'{wrist}_{frame:04d}_obj{obj_id}.png'), rendered)
                        records.append(record)
                        print(frame, wrist, int(obj_id), record['keypoints'], len(record['points']), flush=True)
    result = dict(source=tracks['source'], source_sha256=tracks['source_sha256'],
                  accepted_for_training=False, scope='same-ID mask surface correspondences; no metric ground truth',
                  ratio=.75, max_reprojection_px=2., records=records)
    (args.output / 'points.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', required=True, type=Path)
    parser.add_argument('--tracks', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--frames', nargs='+', type=int, default=[0, 50, 133, 200, 266])
    main(parser.parse_args())
