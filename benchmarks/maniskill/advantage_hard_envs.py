"""Versioned diagnostic scenes; archived training/evaluation environments stay intact."""
import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.envs.tasks.tabletop.eort_visual_variants import opencv_cam2base_to_sapien_pose
from examples.ManiSkill3.franka_hard10k_envs import FrankaHard10KMixin
from examples.ManiSkill3.franka20k_envs import BASES, COLORS, recolor

ENV_IDS = {t: ''.join(p.title() for p in t.split('_'))+'FrankaAdvantageHardV1-v1' for t in BASES}


class AdvantageHardMixin(FrankaHard10KMixin):
    def _load_scene(self, options):
        # Keep the existing four-object annotation capacity. At least two clutter
        # objects share the target's primitive category, but not its named color.
        target_shape = {'pick_sphere': 'sphere', 'place_sphere': 'sphere',
                        'pick_cuboid': 'cuboid', 'lift_peg_upright': 'cuboid'}.get(self.task_key, 'box')
        self.hard_profile = dict(self.hard_profile)
        n = self.hard_profile['clutter_count']
        self.hard_profile['clutter_shapes'] = [target_shape, target_shape]+['cylinder', 'sphere'][:n-2]
        super()._load_scene(options)
        distance = np.linalg.norm(COLORS[:, :3]-COLORS[self._target_color_id, :3], axis=1)
        self.similar_color_ids = np.argsort(distance)[1:]
        for i, actor in enumerate(self.clutter):
            recolor(actor, COLORS[self.similar_color_ids[i % 5]])
        rng = self._visual_rng('diagnostic-table-pattern')
        self.table_tiles = []
        for i in range(4):
            for j in range(4):
                rgba = np.r_[np.clip(self._eort_table_color[:3] * (1 if (i+j)%2 else rng.uniform(.6,.85)), .06,.95), 1]
                self.table_tiles.append(actors.build_box(self.scene, half_sizes=(.1499,.1499,.00001),
                    color=rgba, name=f'diagnostic_table_tile_{i}_{j}', body_type='kinematic',
                    add_collision=False, initial_pose=sapien.Pose(p=[-.57+i*.3,-.45+j*.3,.00012])))
        self._realwhite_wrist_xyz *= 3
        self._realwhite_wrist_euler *= 3
        self._custom_sensor_configs['hand_camera'] = {'pose': sapien.Pose(
            p=self._realwhite_wrist_xyz, q=euler2quat(*self._realwhite_wrist_euler))}

    def _load_lighting(self, options):
        rng = self._visual_rng('diagnostic-light')
        self._eort_light_rgb = (rng.uniform(.5,1.6)*rng.uniform(.8,1.2,3)).astype(np.float32)
        self.scene.set_ambient_light((.28*self._eort_light_rgb).tolist())
        direction = np.r_[rng.uniform(.3,1.5,2), -1.].tolist()
        self.scene.add_directional_light(direction, self._eort_light_rgb.tolist(),
            shadow=self.enable_shadow, shadow_scale=5, shadow_map_size=2048)
        self.scene.add_directional_light([0,0,-1], (.75*self._eort_light_rgb).tolist())
        self.diagnostic_light_direction = direction

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        self._eort_camera_translation_jitter[:,0] *= 5
        self._eort_camera_rotation_jitter[:,0] *= torch.tensor([6.6666667,5,5],device=self.device)
        nominal = Pose.create(opencv_cam2base_to_sapien_pose(self.FRONT_CAM2BASE_CV),device=self.device)
        q = np.stack([euler2quat(*x) for x in self._eort_camera_rotation_jitter[:,0].cpu().numpy()])
        jitter = Pose.create_from_pq(self._eort_camera_translation_jitter[:,0],
            torch.as_tensor(q,dtype=torch.float32,device=self.device))
        self.front_camera_mount.set_pose(self.agent.robot.pose[env_idx]*nominal*jitter)

    def _get_obs_extra(self, info):
        obs = super()._get_obs_extra(info)
        obs['distractor_color_id'] = torch.tensor([[int(self.similar_color_ids[i%5])
            if i<len(self.clutter) else -1 for i in range(4)]],device=self.device)
        obs['diagnostic_light_rgb'] = torch.as_tensor(self._eort_light_rgb,device=self.device)[None]
        obs['diagnostic_light_direction'] = torch.as_tensor(self.diagnostic_light_direction,device=self.device)[None]
        return obs


for task, base in BASES.items():
    cls = type(ENV_IDS[task].replace('-','_'), (AdvantageHardMixin,base),
        dict(task_key=task,SUPPORTED_ROBOTS=['panda_wristcam'],goal_center_offset_x=.15))
    register_env(ENV_IDS[task],max_episode_steps=600)(cls)
