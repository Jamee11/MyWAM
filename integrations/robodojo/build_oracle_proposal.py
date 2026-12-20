"""Assemble experimental EA labels from pose proposals and explicit task roles.

Outputs are deliberately unaccepted diagnostic artifacts. Review with independent
pose, role and visibility evidence before passing any oracle to prepare_labels.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from prepare_labels import sha, targets_from_oracle

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')


def build(episode, poses_path, spec_path, output):
    spec = json.loads(spec_path.read_text())
    proposals = json.loads(poses_path.read_text())
    source_sha = sha(episode)
    if source_sha != spec['source_sha256'] or source_sha != proposals['source_sha256']:
        raise ValueError('Source/pose/role provenance mismatch')
    if spec['poses_sha256'] != sha(poses_path):
        raise ValueError('Pose proposals changed after role specification')
    if output.exists():
        raise FileExistsError('Use a fresh proposal destination')
    pose_index = {(v['frame'], v['object_id']): np.r_[v['center_world_m'], v['quaternion_wxyz']]
                  for v in proposals['records']}
    with h5py.File(episode, 'r') as source:
        eef = np.stack([source[f'state/{arm}_ee_poses'][:] for arm in ('left', 'right')], axis=1)
        if spec['endpoint'] == 'tcp145_world_wxyz':
            rotations = Rotation.from_quat(eef[..., [4, 5, 6, 3]].reshape(-1, 4))
            eef[..., :3] += rotations.apply(np.tile([.145, 0, 0], (len(eef) * 2, 1))).reshape(-1, 2, 3)
        elif spec['endpoint'] != 'link6_world_wxyz':
            raise ValueError('Specify the supported annotation endpoint')
        sizes = [(int(source[f'vision/{camera}/shape'][1]), int(source[f'vision/{camera}/shape'][0]))
                 for camera in CAMERAS]
    length = len(eef)
    identity = np.array([0., 0., 0., 1., 0., 0., 0.], np.float32)
    oracle = dict(eef_pose_world_wxyz=eef.astype(np.float32),
                  track_object_pose_world_wxyz=np.tile(identity, (length, 2, 1)),
                  track_goal_pose_world_wxyz=np.tile(identity, (length, 2, 1)),
                  track_valid=np.zeros((length, 2), np.float32),
                  track_role_id=np.zeros((length, 2), np.int64),
                  track_contact=np.zeros((length, 2), np.float32),
                  track_contact_valid=np.zeros((length, 2), np.float32),
                  goal_valid=np.zeros((length, 2), np.float32),
                  arm_present=np.ones((length, 2), np.float32),
                  ground_bbox_pixels=np.zeros((length, 4, 3, 4), np.float32),
                  ground_bbox_valid=np.zeros((length, 4, 3), np.float32))
    tracks = {}
    for camera, entry in spec['tracks'].items():
        directory = Path(entry['directory'])
        metadata_path = directory / 'tracks.json'
        metadata = json.loads(metadata_path.read_text())
        if metadata['source_sha256'] != source_sha or sha(metadata_path) != entry['tracks_sha256']:
            raise ValueError('Tracking/source specification mismatch')
        tracks[camera] = directory
    for role in spec['roles']:
        arm = ('left', 'right').index(role['arm'])
        start, end = role['start'], role['end']  # end exclusive, source frames
        if not 0 <= start < end <= length or int(role['role_id']) <= 0:
            raise ValueError('Invalid role interval or identity')
        if np.any(oracle['track_valid'][start:end, arm]):
            raise ValueError('Overlapping role intervals')
        for frame in range(start, end):
            obj = pose_index.get((frame, role['object_id']))
            if obj is None:
                continue
            oracle['track_object_pose_world_wxyz'][frame, arm] = obj
            oracle['track_valid'][frame, arm] = 1
            oracle['track_role_id'][frame, arm] = role['role_id']
            goal = pose_index.get((frame, role.get('goal_id')))
            if goal is not None:
                oracle['track_goal_pose_world_wxyz'][frame, arm] = goal
                oracle['goal_valid'][frame, arm] = 1
            for camera, directory in tracks.items():
                with np.load(directory / f'{camera}_{frame:04d}.npz', allow_pickle=False) as track:
                    masks = dict(zip(track['object_ids'], track['masks']))
                    for slot, identity_id in ((arm * 2, role['object_id']),
                                              (arm * 2 + 1, role.get('goal_id') if goal is not None else None)):
                        if identity_id not in masks:
                            continue
                        y, x = np.nonzero(masks[identity_id])
                        if len(x):
                            view = CAMERAS.index(camera)
                            oracle['ground_bbox_pixels'][frame, slot, view] = [x.min(), y.min(), x.max()+1, y.max()+1]
                            oracle['ground_bbox_valid'][frame, slot, view] = 1
    # Reuse existing target semantics; all unknown physical contacts stay masked.
    labels = targets_from_oracle(oracle, sizes, episode.parents[2].name)
    labels[:, 10:12] = 0
    output.mkdir(parents=True)
    np.savez_compressed(output / 'oracle_proposal.npz', **oracle)
    np.savez_compressed(output / 'targets_proposal.npz', targets=labels)
    review = dict(accepted=False, endpoint=spec['endpoint'], source_sha256=source_sha,
                  oracle_sha256=sha(output / 'oracle_proposal.npz'),
                  reason='Experimental reconstruction and explicit proposed roles; independent semantic/pose/visibility acceptance pending.')
    (output / 'review_pending.json').write_text(json.dumps(review, indent=2) + '\n')
    metadata = dict(accepted_for_training=False, source=str(episode.resolve()), source_sha256=source_sha,
                    poses=str(poses_path.resolve()), poses_sha256=sha(poses_path),
                    spec=str(spec_path.resolve()), spec_sha256=sha(spec_path), endpoint=spec['endpoint'],
                    frames=length, tracked_arm_frames=int(oracle['track_valid'].sum()),
                    contact_supervised_arm_frames=0, goal_arm_frames=int(oracle['goal_valid'].sum()),
                    plan_valid_by_horizon=labels[:, 64:70].reshape(length, 3, 2).sum((0, 2)).tolist(),
                    grounding_boxes=int(oracle['ground_bbox_valid'].sum()),
                    note='Targets are diagnostic only. Reviewed prepare_labels conversion is still required.')
    (output / 'proposal.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('episode', 'poses', 'spec', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    build(args.episode, args.poses, args.spec, args.output)
