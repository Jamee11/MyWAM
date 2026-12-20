"""Finite native X5 articulation test using the unchanged official robot config."""
import argparse
import faulthandler
import json
from pathlib import Path
import signal
import sys
import traceback

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / 'RoboDojo'))

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, enable_cameras=False, device='cuda:0', multi_gpu=False,
                  kit_args='--/app/extensions/registryEnabled=false --ext-folder '
                  + str(here / 'runtime_extensions')).app
faulthandler.register(signal.SIGUSR1, all_threads=False)
try:
    import numpy as np
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation
    from env.robot_manager.robot_config.x5 import get_robot_config

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device='cuda:0', dt=.01))
    cfg = get_robot_config()
    cfg.prim_path = '/World/X5Probe'
    robot = Articulation(cfg)
    print('PROBE: official X5 spawned; resetting physics', flush=True)
    sim.reset()
    robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),
                                  torch.zeros_like(robot.data.default_joint_vel))
    robot.reset()
    index = robot.joint_names.index('joint1')
    target = robot.data.default_joint_pos.clone()
    samples = []
    for step in range(200):
        if step == 20:
            target[:, index] += .05
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(sim.get_physics_dt())
        if step % 10 == 0 or step == 199:
            samples.append(dict(step=step, joint_positions=robot.data.joint_pos[0].cpu().tolist()))
    actual = robot.data.joint_pos.cpu().numpy()
    target_np = target.cpu().numpy()
    assert np.isfinite(actual).all() and torch.isfinite(robot.data.body_pos_w).all()
    joint1_error = float(abs(actual[0, index] - target_np[0, index]))
    movement = float(actual[0, index] - samples[0]['joint_positions'][index])
    assert joint1_error < .01 and movement > .03, (joint1_error, movement)
    result = dict(native_x5_physics_passed=True, steps=200, dt=.01,
                  joint_names=robot.joint_names, commanded_joint1_delta_rad=.05,
                  actual_joint1_delta_rad=movement, final_joint1_error_rad=joint1_error,
                  official_usd_path=cfg.spawn.usd_path, samples=samples,
                  scope='One official X5 articulation and implicit actuator response; '
                  'no tabletop contact, dual-arm planner, policy or task success acceptance.')
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
except Exception as error:
    traceback.print_exc()
    (args.output / 'failure.json').write_text(json.dumps(dict(
        native_x5_physics_passed=False, error_type=type(error).__name__, error=str(error)),
        indent=2) + '\n')
    raise
finally:
    if 'sim' in locals():
        sim.clear_instance()
    app.close()
