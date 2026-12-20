"""Convert reviewed per-episode oracle sidecars to the existing 130-D targets.

Requires recovered annotations; it never fabricates absent source labels.
Review explicitly selects native link6 or the pinned X5 local-X +0.145m TCP.
Native action/proprio and saved raw EEF poses always retain link6 coordinates.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from openwam.dataloader.ea_rsig_lite import targets_from_oracle
from openwam.dataloader.utils.poses import arms_to_eef20
from openwam.ea_lite_contract import tcp_context_from_eef20


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare(episode, oracle_path, review_path, output):
    review = json.loads(review_path.read_text())
    if review.get('source_sha256') != sha(episode):
        raise ValueError('Annotation provenance differs from source episode')
    endpoint = review.get('endpoint')
    if review.get('accepted') is not True or endpoint not in ('link6_world_wxyz', 'tcp145_world_wxyz'):
        raise ValueError('Need reviewed annotations with explicit link6 or X5 TCP endpoint')
    if review.get('oracle_sha256') != sha(oracle_path):
        raise ValueError('Reviewed oracle has changed')
    with np.load(oracle_path, allow_pickle=False) as archive:
        oracle = {key: archive[key] for key in archive.files}
    with h5py.File(episode, 'r') as file:
        eef = np.stack([file[f'state/{arm}_ee_poses'][:] for arm in ('left', 'right')], axis=1)
        effectors = arms_to_eef20(
            eef[:, 0], file['state/left_ee_joint_states'][:],
            eef[:, 1], file['state/right_ee_joint_states'][:],
        ).reshape(-1, 2, 10).astype(np.float32)
        expected_eef = eef.copy()
        if endpoint == 'tcp145_world_wxyz':
            # Pinned X5 robot_config.yml gripper_bias; native action/proprio stay link6.
            effectors = tcp_context_from_eef20(effectors.reshape(-1, 20), offset=.145)
            expected_eef[..., :3] = effectors[..., :3]
        annotated_eef = oracle['eef_pose_world_wxyz']
        if annotated_eef.shape != expected_eef.shape or not np.allclose(annotated_eef, expected_eef, atol=2e-5, rtol=0):
            raise ValueError('Oracle endpoint does not match observed source geometry')
        sizes = []
        for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            height, width, _ = file[f'vision/{camera}/shape'][:]
            sizes.append((int(width), int(height)))
    labels = targets_from_oracle(oracle, sizes, episode.parents[2].name)
    # The existing loss has a separate contact-valid mask. Reconstructed
    # geometry must not silently turn an unknown physical contact into "no".
    if 'track_contact_valid' in oracle:
        contact_valid = np.asarray(oracle['track_contact_valid'])
        if (contact_valid.shape != (len(labels), 2)
                or not np.all((contact_valid == 0) | (contact_valid == 1))
                or np.any(contact_valid > oracle['track_valid'])):
            raise ValueError('Contact validity must be binary and within tracked-object validity')
        labels[:, 10:12] = contact_valid
    goal_valid = labels[:, 14:16]
    boxes_valid = labels[:, 118:130].reshape(-1, 4, 3)
    boxes_valid[:, 1] *= goal_valid[:, :1]
    boxes_valid[:, 3] *= goal_valid[:, 1:2]
    if not np.any(labels[:, :2] > .5):
        raise ValueError('No accepted tracked objects: cannot claim annotation success')
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError('Use a fresh annotation destination')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        np.savez_compressed(stream, targets=labels, effectors=effectors,
                            eef_pose_world_wxyz=eef,
                            arm_present=oracle['arm_present'])
    contract = 'robodojo_ea_rsig130_tcp145_v1' if endpoint == 'tcp145_world_wxyz' else 'robodojo_ea_rsig130_link6_v1'
    provenance = dict(contract=contract, source=str(episode.resolve()),
                      source_sha256=review['source_sha256'], oracle_sha256=review['oracle_sha256'],
                      review=str(review_path.resolve()), review_sha256=sha(review_path),
                      labels_sha256=sha(output), endpoint=endpoint,
                      context_offset_local_x_m=.145 if endpoint == 'tcp145_world_wxyz' else 0.,
                      contact_supervised_arm_frames=int(np.sum(labels[:, 10:12])),
                      plan_horizons=[8, 16, 32], frames=len(labels))
    output.with_suffix('.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('episode', 'oracle', 'review', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    prepare(args.episode, args.oracle, args.review, args.output)
