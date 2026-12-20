"""Finite native IsaacLab RGB-D render/calibration check with known cube geometry.

Uses built-in geometry, not benchmark assets or an external policy service.
This does not test robot physics, task success or the released demonstrations.
"""
import argparse
import faulthandler
import json
import os
import signal
import traceback
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--device', default='cuda:0')
parser.add_argument('--steps', type=int, default=24)
parser.add_argument('--experience', default='')
parser.add_argument('--extension-folder', type=Path)
parser.add_argument('--renderer-gpu', type=int)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError('Use a fresh render destination')
args.output.mkdir(parents=True)

from isaaclab.app import AppLauncher

kit_args = '--/app/extensions/registryEnabled=false'
if args.extension_folder is not None:
    kit_args += ' --ext-folder ' + str(args.extension_folder.resolve())
if args.renderer_gpu is not None:
    kit_args += ' --/renderer/activeGpu=' + str(args.renderer_gpu)
app = AppLauncher(headless=True, enable_cameras=True, device=args.device, multi_gpu=False,
                  experience=args.experience,
                  kit_args=kit_args).app
# Permit stack diagnosis of this probe without attaching a debugger or changing
# system ptrace settings. Kit handles SIGINT itself, without a Python traceback.
faulthandler.register(signal.SIGUSR1, all_threads=False)
print('PROBE: application ready; SIGUSR1 dumps the current Python stack', flush=True)
try:
    import numpy as np
    import torch
    from PIL import Image
    from scipy.spatial.transform import Rotation
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import Camera, CameraCfg
    from geometry import project, masked_depth_points
    from fit_box_surfaces import fit_box

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=args.device, dt=.01))
    light = sim_utils.DistantLightCfg(intensity=3000., color=(1., 1., 1.))
    light.func('/World/ProbeLight', light)
    ambient = sim_utils.DomeLightCfg(intensity=1000., color=(1., 1., 1.))
    ambient.func('/World/ProbeAmbient', ambient)
    center = np.array([0., 0., .8])
    cube = sim_utils.CuboidCfg(size=(.035, .035, .035),
                             visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.9, .05, .05)))
    cube.func('/World/ProbeCube', cube, translation=tuple(center))
    camera_cfg = CameraCfg(prim_path='/World/ProbeCamera', update_period=0,
                           height=240, width=320, data_types=['rgb', 'distance_to_image_plane'],
                           spawn=sim_utils.PinholeCameraCfg(focal_length=24., horizontal_aperture=20.955,
                                                            clipping_range=(.01, 10.)))
    camera = Camera(camera_cfg)
    print('PROBE: scene ready; resetting simulation', flush=True)
    sim.reset()
    print('PROBE: simulation reset returned', flush=True)
    camera.set_world_poses_from_view(torch.tensor([[.2, -.3, 1.0]], device=args.device),
                                     torch.tensor([center.tolist()], device=args.device))
    # CameraCfg leaves pose refresh disabled by default. Reset after moving the
    # static camera so its public pose buffers describe the rendered view.
    camera.reset()
    for step in range(args.steps):
        print(f'PROBE: step {step} begin', flush=True)
        sim.step()
        camera.update(sim.get_physics_dt())
        print(f'PROBE: step {step} complete', flush=True)
    rgb = camera.data.output['rgb'][0, ..., :3].cpu().numpy()
    depth = camera.data.output['distance_to_image_plane'][0, ..., 0].cpu().numpy()
    intrinsic = camera.data.intrinsic_matrices[0].cpu().numpy()
    position = camera.data.pos_w[0].cpu().numpy()
    quaternion = camera.data.quat_w_opengl[0].cpu().numpy()
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
    transform[:3, 3] = position
    mask = (rgb[..., 0].astype(float) > 1.5 * rgb[..., 1]) & (rgb[..., 0] > 50)
    valid = mask & np.isfinite(depth) & (depth > 0) & (depth < 10)
    assert rgb.shape == (240, 320, 3) and valid.sum() > 50, 'No rendered cube RGB-D'
    depth_mm = np.zeros(depth.shape, np.uint16)
    depth_mm[valid] = (depth[valid] * 1000).astype(np.uint16)
    points = masked_depth_points(depth_mm, valid, intrinsic, transform)
    delta = np.abs(points - center) - .0175
    distance = np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(delta.max(1), 0)
    median_error = float(np.median(np.abs(distance)))
    assert median_error < .002, f'RGB-D world surface mismatch: {median_error}m'
    fitted = fit_box(points, [.035] * 3)
    fit_center_error = float(np.linalg.norm(np.array(fitted['center_world_m']) - center))
    fit_rotation = Rotation.from_quat(np.array(fitted['quaternion_wxyz'])[[1, 2, 3, 0]])
    symmetry_error = float(np.rad2deg((fit_rotation * Rotation.create_group('O')).magnitude().min()))
    corners = center + np.array([(x, y, z) for x in (-.0175, .0175)
                                for y in (-.0175, .0175) for z in (-.0175, .0175)])
    pixels, _ = project(corners, intrinsic, transform)
    Image.fromarray(rgb).save(args.output / 'rgb.png')
    np.savez_compressed(args.output / 'capture.npz', rgb=rgb, depth_m=depth,
                        intrinsic=intrinsic, camera_to_world=transform, cube_center=center)
    result = dict(native_render_passed=True, device=args.device, steps=args.steps,
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  renderer_gpu=args.renderer_gpu,
                  cube_pixels=int(valid.sum()), median_known_surface_error_m=median_error,
                  known_cube_fit=fitted, fitted_center_error_m=fit_center_error,
                  fitted_cube_symmetry_rotation_error_deg=symmetry_error,
                  known_pose_fit_passed=fit_center_error < .003 and symmetry_error < 5.,
                  projected_cube_bounds_xyxy=np.r_[pixels.min(0), pixels.max(0)].tolist(),
                  scope='Static native RGB-D rendering and world geometry only; no benchmark or robot acceptance.')
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
except Exception as error:
    traceback.print_exc()
    (args.output / 'failure.json').write_text(json.dumps(dict(
        native_render_passed=False, error_type=type(error).__name__,
        error=str(error)), indent=2) + '\n')
    raise
finally:
    # Match IsaacLab's own test teardown: unsubscribe its STOP callback before
    # Replicator stops the timeline, otherwise this callback keeps rendering.
    if 'sim' in locals():
        sim.clear_instance()
    app.close()
