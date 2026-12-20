"""Shape-constrained box pose proposals from observed depth surfaces.

This experiment assumes the selected rigid objects share the specified box size.
It does not infer contact, validate semantic identity, or certify pose accuracy.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def fit_box(points, extents, rotation_hint=None):
    points = np.asarray(points, np.float64)
    # Uniform spatial support prevents the nearer wrist view dominating by pixels.
    _, indices = np.unique(np.floor(points / .001).astype(np.int64), axis=0, return_index=True)
    points = points[np.sort(indices)]
    if len(points) > 2048:
        points = points[np.linspace(0, len(points) - 1, 2048).astype(int)]
    if len(points) < 30:
        raise ValueError('Insufficient observed surface support')
    half = np.asarray(extents) / 2
    center = (np.quantile(points, .05, axis=0) + np.quantile(points, .95, axis=0)) / 2

    def residual(parameters):
        local = (points - parameters[:3]) @ Rotation.from_rotvec(parameters[3:]).as_matrix()
        delta = np.abs(local) - half
        return np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(delta.max(axis=1), 0)

    hint = Rotation.identity() if rotation_hint is None else Rotation.from_quat(np.asarray(rotation_hint)[[1, 2, 3, 0]])
    result = least_squares(residual, np.r_[center, hint.as_rotvec()], loss='soft_l1',
                           f_scale=.001, x_scale='jac', max_nfev=100)
    singular = np.linalg.svd(result.jac * np.r_[extents, np.ones(3)], compute_uv=False)
    rotation = Rotation.from_rotvec(result.x[3:])
    if rotation_hint is not None and np.allclose(extents, extents[0]):
        # A cube has24 equivalent shape frames. Pick the nearest previous frame;
        # this is a continuity convention, not recovery of texture-defined axes.
        equivalents = rotation * Rotation.create_group('O')
        rotation = equivalents[np.argmin((hint.inv() * equivalents).magnitude())]
    quat_xyzw = rotation.as_quat()
    distances = np.abs(residual(result.x))
    return dict(center_world_m=result.x[:3].tolist(), quaternion_wxyz=quat_xyzw[[3, 0, 1, 2]].tolist(),
                surface_rms_m=float(np.sqrt(np.mean(residual(result.x) ** 2))),
                surface_median_abs_m=float(np.median(distances)),
                surface_p90_abs_m=float(np.quantile(distances, .9)),
                surface_within_2mm_fraction=float(np.mean(distances < .002)),
                surface_points=len(points), scaled_jacobian_singular_values=singular.tolist(),
                optimizer_success=bool(result.success), evaluations=result.nfev)


def main(args):
    provenance = json.loads((args.clouds / 'provenance.json').read_text())
    if args.output.exists():
        raise FileExistsError('Use a fresh pose-proposal destination')
    records = []
    previous = {}
    frames = sorted({int(p.stem.split('_')[-2]) for p in args.clouds.glob('*_clouds.npz')}) if args.all_frames else args.frames
    for frame in frames:
        objects = {}
        cameras = []
        for path in sorted(args.clouds.glob(f'*_{frame:04d}_clouds.npz')):
            cameras.append(path.name)
            with np.load(path, allow_pickle=False) as data:
                for key in data.files:
                    if len(data[key]):
                        objects.setdefault(key, []).append(data[key])
        for key, points in objects.items():
            merged = np.concatenate(points)
            if len(merged) < 30:
                continue
            result = fit_box(merged, [args.side] * 3, previous.get(key) if args.temporal else None)
            if args.temporal:
                previous[key] = result['quaternion_wxyz']
            records.append(dict(frame=frame, object_id=int(key), **result))
            print(frame, key, result['center_world_m'], result['surface_rms_m'], flush=True)
    output = dict(source_sha256=provenance['source_sha256'], box_extents_m=[args.side] * 3,
                  temporal_rotation_convention=args.temporal,
                  assumptions='rigid box geometry; zero initial orientation for local optimization; no independent pose truth',
                  accepted_for_training=False, records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clouds', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--side', type=float, required=True)
    parser.add_argument('--frames', nargs='+', type=int, default=[0, 50, 133, 200, 266])
    parser.add_argument('--all-frames', action='store_true')
    parser.add_argument('--temporal', action='store_true')
    main(parser.parse_args())
