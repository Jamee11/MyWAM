"""Independent current-release RGB adapter; shared training semantics unchanged.

The inherited reader supervises achieved state[t+1:t+33], matching its original
contract. Native action targets are exposed separately for annotation/audits.
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE / 'RoboDojo'))
from XPolicyLab.utils.process_data import decode_image_bit
from openwam.dataloader.robodojo import RoboDojoDataset

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')


class CurrentReleaseDataset(RoboDojoDataset):
    """Opt-in RGB correction with existing sampling/transforms/normalization."""

    def _frame(self, handle, camera, frame_index):
        return Image.fromarray(decode_image_bit(handle[f'vision/{camera}/colors'][frame_index]))


def annotation_frame(handle, frame_index):
    """Read observed input and native next-frame target without resampling.

    All poses stay in the source env/world frame, wxyz, with no TCP offset.
    Camera extrinsics remain camera-to-world. No object labels are invented.
    """
    cameras = {}
    for camera in CAMERAS:
        group = handle[f'vision/{camera}']
        cameras[camera] = dict(
            rgb=decode_image_bit(group['colors'][frame_index]),
            intrinsic=group['intrinsic_matrix'][:],
            camera_to_world=group['extrinsic_matrix'][frame_index])
    values = {}
    for branch in ('state', 'action'):
        values[branch] = {
            f'{arm}_{field}': np.asarray(handle[f'{branch}/{arm}_{field}'][frame_index])
            for arm in ('left', 'right')
            for field in ('ee_poses', 'ee_joint_states', 'arm_joint_states')
        }
    return dict(frame=frame_index, cameras=cameras, **values)
