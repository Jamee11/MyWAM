"""Experimental short-term rigid motion from masked RGB-D correspondences.

Uses temporal image features instead of assigning cube axes from shape alone.
Outputs relative motion proposals, never accepted object poses or contact.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent / 'RoboDojo'))
from XPolicyLab.utils.process_data import decode_image_bit
from geometry import CAMERA_AXES


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def rigid_fit(first, second):
    a, b = first.mean(0), second.mean(0)
    u, singular, vt = np.linalg.svd((first - a).T @ (second - b))
    rotation = vt.T @ np.diag([1., 1., np.linalg.det(vt.T @ u.T)]) @ u.T
    return rotation, b - rotation @ a, singular


def robust_motion(first, second, threshold=.002):
    if len(first) < 6:
        return None
    rng = np.random.default_rng(42)
    best = np.zeros(len(first), bool)
    for _ in range(200):
        indices = rng.choice(len(first), 3, replace=False)
        rotation, translation, singular = rigid_fit(first[indices], second[indices])
        if singular[1] < 1e-9:
            continue
        good = np.linalg.norm(first @ rotation.T + translation - second, axis=1) < threshold
        if good.sum() > best.sum():
            best = good
    if best.sum() < 6:
        return None
    rotation, translation, singular = rigid_fit(first[best], second[best])
    errors = np.linalg.norm(first @ rotation.T + translation - second, axis=1)
    return dict(rotation_matrix=rotation.tolist(), translation_world_m=translation.tolist(),
                rotation_deg=float(np.rad2deg(Rotation.from_matrix(rotation).magnitude())),
                correspondences=len(first), inliers=int(best.sum()),
                inlier_fraction=float(best.mean()),
                inlier_median_error_m=float(np.median(errors[best])),
                support_singular_values=singular.tolist())


def unproject(pixels, depth, intrinsic, transform):
    xy = np.rint(pixels).astype(int)
    z = depth[xy[:, 1], xy[:, 0]].astype(float) / 1000.
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(intrinsic).T
    world = (rays * z[:, None]) @ CAMERA_AXES @ transform[:3, :3].T + transform[:3, 3]
    return world, (z > 0) & (z < 65.535)


def correspondences(images, masks, depths, intrinsic, transforms):
    eroded = [cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) for mask in masks]
    corners = cv2.goodFeaturesToTrack(images[0], 200, .005, 2, mask=eroded[0], blockSize=3)
    if corners is None:
        return np.empty((0, 3)), np.empty((0, 3))
    next_points, forward, _ = cv2.calcOpticalFlowPyrLK(images[0], images[1], corners, None, winSize=(15, 15), maxLevel=3)
    previous, backward, _ = cv2.calcOpticalFlowPyrLK(images[1], images[0], next_points, None, winSize=(15, 15), maxLevel=3)
    first, second = corners[:, 0], next_points[:, 0]
    good = (forward[:, 0] > 0) & (backward[:, 0] > 0)
    good &= np.linalg.norm(previous[:, 0] - first, axis=1) < .5
    height, width = images[1].shape
    good &= (second[:, 0] >= 0) & (second[:, 0] < width - 1)
    good &= (second[:, 1] >= 0) & (second[:, 1] < height - 1)
    first, second = first[good], second[good]
    xy = np.rint(second).astype(int)
    good = eroded[1][xy[:, 1], xy[:, 0]] > 0
    first, second = first[good], second[good]
    a, av = unproject(first, depths[0], intrinsic, transforms[0])
    b, bv = unproject(second, depths[1], intrinsic, transforms[1])
    return a[av & bv], b[av & bv]


def main(args):
    provenance = json.loads((args.depth / 'provenance.json').read_text())
    tracks = json.loads((args.tracks / 'tracks.json').read_text())
    source_sha = sha(args.episode)
    if (source_sha != tracks['source_sha256'] or source_sha != provenance['source_sha256']
            or sha(args.tracks / 'tracks.json') != provenance['tracks_sha256']):
        raise ValueError('RGB/depth/track provenance mismatch')
    if args.output.exists():
        raise FileExistsError('Use a fresh motion-proposal destination')
    records = []
    with h5py.File(args.episode, 'r') as episode:
        for frame in args.frames:
            merged = {}
            for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
                group = episode[f'vision/{camera}']
                images = [cv2.cvtColor(decode_image_bit(group['colors'][i]), cv2.COLOR_RGB2GRAY) for i in (frame, frame + 1)]
                depths = [np.load(args.depth / f'{camera}_{i:04d}_depth.npy') for i in (frame, frame + 1)]
                transforms = [group['extrinsic_matrix'][i] for i in (frame, frame + 1)]
                masks = []
                for i in (frame, frame + 1):
                    with np.load(args.tracks / f'{camera}_{i:04d}.npz') as data:
                        masks.append(dict(zip(data['object_ids'], data['masks'])))
                for identity in masks[0].keys() & masks[1].keys():
                    pair = correspondences(images, [m[identity] for m in masks], depths,
                                           group['intrinsic_matrix'][:], transforms)
                    merged.setdefault(int(identity), []).append(pair)
            for identity, pairs in merged.items():
                first = np.concatenate([pair[0] for pair in pairs])
                second = np.concatenate([pair[1] for pair in pairs])
                records.append(dict(frame=frame, next_frame=frame + 1, object_id=identity,
                                    motion=robust_motion(first, second)))
            print('motion proposals', frame, flush=True)
    result = dict(source_sha256=source_sha, accepted_for_training=False,
                  note='Temporal RGB-D rigid motion proposals only; no absolute axes, object roles, contact or independent accuracy acceptance.',
                  records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('episode', 'tracks', 'depth', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--frames', type=int, nargs='+', default=[0, 34, 50, 64, 117, 133, 148, 194, 210, 226])
    main(parser.parse_args())
