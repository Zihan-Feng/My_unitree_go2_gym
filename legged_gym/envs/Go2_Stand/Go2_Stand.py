from legged_gym import LEGGED_GYM_ROOT_DIR, envs
from time import time
from warnings import WarningMessage
import numpy as np
import os

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch
from torch import Tensor
from typing import Tuple, Dict

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.terrain import Terrain
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi, torch_rand_sqrt_float
from legged_gym.utils.helpers import class_to_dict
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg
from legged_gym.envs.Go2_Stand.Go2_Stand_Config import Go2_Stand_Cfg_Yu, Go2_Stand_PPO_Yu
def get_euler_xyz_tensor(quat):
    r, p, w = get_euler_xyz(quat)
    # stack r, p, w in dim1
    euler_xyz = torch.stack((r, p, w), dim=1)
    euler_xyz[euler_xyz > np.pi] -= 2 * np.pi
    return euler_xyz
class Go2_Stand_Robot(BaseTask):
    def __init__(self, cfg: Go2_Stand_Cfg_Yu, sim_params, physics_engine, sim_device, headless):
        """ Parses the provided config file,
            calls create_sim() (which creates, simulation, terrain and environments),
            initilizes pytorch buffers used during training

        Args:
            cfg (Dict): Environment config file
            sim_params (gymapi.SimParams): simulation parameters
            physics_engine (gymapi.SimType): gymapi.SIM_PHYSX (must be PhysX)
            device_type (string): 'cuda' or 'cpu'
            device_id (int): 0, 1, ...
            headless (bool): Run without rendering if True
        """
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None
        self.debug_viz = False
        self.init_done = False
        self._parse_cfg(self.cfg)
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)

        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        self._init_buffers()
        self._prepare_reward_function()
        self.init_done = True

    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """
        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)

        self.delayed_actions = self.actions.clone().view(self.num_envs, 1, self.num_actions).repeat(1, self.cfg.control.decimation, 1)
        delay_steps = torch.randint(0, self.cfg.control.decimation, (self.num_envs, 1), device=self.device)
        if self.cfg.domain_rand.delay:
            for i in range(self.cfg.control.decimation):
                self.delayed_actions[:, i] = self.last_actions + (self.actions - self.last_actions) * (i >= delay_steps)
        # step physics and render each frame
        self.render()
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.delayed_actions[:, _]).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            # 持续外力/力矩必须在每个物理子步 simulate 之前重新施加（ENV_SPACE，世界系）
            self._apply_persistent_disturbance()
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        self.post_physics_step()

        # return clipped obs, clipped states (None), rewards, dones and infos
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
            self.prev_privileged_obs_buf = torch.clip(self.prev_privileged_obs_buf, -clip_obs, clip_obs)
        # DreamWaQ API: obs, privileged, prev_privileged, obs_hist, rew, reset, extras
        return self.obs_buf, self.privileged_obs_buf, self.prev_privileged_obs_buf, self.obs_hist_buf, self.rew_buf, self.reset_buf, self.extras

    def get_observations(self):
        return self.obs_buf, self.obs_hist_buf

    def get_privileged_observations(self):
        return self.privileged_obs_buf, self.prev_privileged_obs_buf

    def reset(self):
        """ Reset all robots"""
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        obs, privileged_obs, prev_privileged_obs, obs_history, _, _, _ = self.step(torch.zeros(self.num_envs, self.num_actions, device=self.device, requires_grad=False))
        return obs, privileged_obs, prev_privileged_obs, obs_history

    def post_physics_step(self):
        """ check terminations, compute observations and rewards
            calls self._post_physics_step_callback() for common computations 
            calls self._draw_debug_vis() if needed
        """
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.episode_length_buf += 1
        self.common_step_counter += 1

        # prepare quantities
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.feet_pos = self.rigid_state[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_state[:, self.feet_indices, 7:10]
        self.front_feet_pos = self.rigid_state[:, self.front_foot_indices, 0:3]
        self.rear_feet_pos = self.rigid_state[:, self.rear_foot_indices, 0:3]
        self.rear_feet_vel = self.rigid_state[:, self.rear_foot_indices, 7:10]
        self._update_gait()
        self._post_physics_step_callback()
        self.base_euler_xyz = get_euler_xyz_tensor(self.base_quat)
        self._update_heading()
        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()

        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        # 修复上游残留 bug：当本步无环境 reset (len(env_ids)==0) 时，reset_idx 提前返回会导致
        # self.extras["time_outs"] 一直残留上一轮全员超时的 True 张量，每步多加 gamma*V(s) 把 value_loss 打爆到 8e4
        self.extras = {}
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf
        self.reset_idx(env_ids)

        self.compute_observations() # in some cases a simulation step might be required to refresh some obs (for example body positions)

        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()

    def check_termination(self):
        """ Check if environments need to be reset
        """
        # 仅按机身/终止接触件触地与回合超时终止，允许大俯仰起身及受扰后自主恢复
        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1., dim=1)
        self.time_out_buf = self.episode_length_buf > self.max_episode_length # no terminal reward for time-outs
        self.reset_buf |= self.time_out_buf

    def reset_idx(self, env_ids):
        """ Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._resample_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers

        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        if len(env_ids) == 0:
            return
        # update curriculum
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        # avoid updating command curriculum at each step since the maximum command is common to all envs
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length==0):
            self.update_command_curriculum(env_ids)
        
        # reset robot states
        self._reset_dofs(env_ids)  # 关节角度在 [0.5, 1.5] 倍默认角间随机初始化，速度置零
        self._reset_root_states(env_ids)  # 根节点位置与初始线/角速度随机初始化

        self._resample_commands(env_ids)
        if self.cfg.domain_rand.randomize_pd_gains:
            self.p_gains_multiplier[env_ids, :] = torch_rand_float(self.cfg.domain_rand.stiffness_multiplier_range[0], self.cfg.domain_rand.stiffness_multiplier_range[1], (len(env_ids), self.num_actions), device=self.device)
            self.d_gains_multiplier[env_ids, :] = torch_rand_float(self.cfg.domain_rand.damping_multiplier_range[0], self.cfg.domain_rand.damping_multiplier_range[1], (len(env_ids), self.num_actions), device=self.device)
            self.torques_multiplier[env_ids, :] = torch_rand_float(self.cfg.domain_rand.torque_multiplier_range[0], self.cfg.domain_rand.torque_multiplier_range[1], (len(env_ids), self.num_actions), device=self.device)

        # reset buffers
        self.last_actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        # 清理该批 env 的抗扰状态（外力/力矩立即归零，倒计时重新随机错峰）
        self._reset_disturbance_idx(env_ids)
        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        # 记录抗扰课程缩放，便于监控曲线
        self.extras["episode"]["disturbance_scale"] = self._get_disturbance_scale()
        # log additional curriculum info
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf
        self.base_euler_xyz = get_euler_xyz_tensor(self.base_quat)
        self._update_heading()
        self.obs_hist_buf[env_ids] = 0
        self.prev_privileged_obs_buf[env_ids] = 0
    def compute_reward(self):
        """ Compute rewards
            Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
            adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew
    def _get_phase(self):
        """全局归一化相位 ∈ [0, 1)。"""
        return self.phase

    def _update_gait(self):
        """更新全局相位 / 各腿相位，并做接触滤波。
        四足对角小跑 offsets=[0, 0.5, 0.5, 0]（FL, FR, RL, RR）；
        占空比按模式取值：四足 duty=0.5，双足（handstand/legstand）duty=0.6。
        """
        period = self.cfg.rewards.cycle_time
        cmd = self.stand_command.squeeze(-1)
        duty = torch.where(
            cmd == 0,
            torch.tensor(self.cfg.rewards.duty_factor_quad, device=self.device),
            torch.tensor(self.cfg.rewards.duty_factor_biped, device=self.device),
        ).unsqueeze(1)  # (num_envs, 1) 与 leg_phase (num_envs, 4) 广播
        self.phase = (self.episode_length_buf * self.dt) % period / period
        self.leg_phase = (self.phase.unsqueeze(1) + self.gait_offsets) % 1.0
        self.is_stance = self.leg_phase < duty
        # 零速门控（Humanoid-Gym 思路）：后腿站立 + 零速命令时，期望两后脚同时支撑，不再催单脚抬起
        still = self._handstand_zero_cmd_mask()
        if torch.any(still):
            self.is_stance[still] = True

        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        self.contact_filt = torch.logical_or(contact, self.last_contacts_all)
        self.last_contacts_all = contact

    def compute_observations(self):
        """ Computes observations (DreamWaQ: hist + prev_privileged + [obs|lin_vel|...]) """
        contact_mask = self.contact_forces[:, self.feet_indices, 2] > 1.
        # 分腿步态时钟：四腿各自 sin/cos 相位共 8 维，将腿间对角相位差显式送入观测
        clock_input = torch.cat([torch.sin(2 * torch.pi * self.leg_phase),
                                 torch.cos(2 * torch.pi * self.leg_phase)], dim=-1)

        # History: append previous obs (exclude current frame)
        self.obs_hist_buf = torch.cat((self.obs_hist_buf[:, self.num_obs:], self.obs_buf), dim=-1)
        self.prev_privileged_obs_buf = self.privileged_obs_buf.clone()
        reset_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(reset_ids) > 0:
            self.prev_privileged_obs_buf[reset_ids] = 0

        # 54 维：[0:3]角速度 [3:6]重力 [6:9]命令 [9:21]关节角 [21:33]关节速
        # [33:45]动作 [45:53]分腿相位sin/cos×4 [53:54]stand_command
        self.obs_buf = torch.cat((
                                    self.base_ang_vel  * self.obs_scales.ang_vel,#3 基座角速度
                                    self.projected_gravity,#3 重力投影
                                    self.commands[:, :3] * self.commands_scale,#3 控制
                                    (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,#12 关节位置
                                    self.dof_vel * self.obs_scales.dof_vel,#12 关节速度
                                    self.actions,#12 动作
                                    clock_input,#8 分腿相位 (紧贴 stand_command 前)
                                    self.stand_command,#1 ∈ {-1 handstand, 0 四足, 1 legstand}
                                    ),dim=-1)
        domain_randomization_info = torch.cat((
                    self.added_base_masses,        # 1
                    self.added_base_com,          # 3
                    self.p_gains_multiplier ,             # num_actions
                    self.d_gains_multiplier,             # num_actions
                    self.torques_multiplier,             # num_actions
                    self.joint_armatures,         # 1
                    self.joint_friction_coeffs,        # 1
                    self.joint_damping_coeffs,          # 1
                    self.restitution_coeffs,
                    self.friction_coeffs,
            ), dim=-1)

        # DreamWaQ CENet vel slice: privileged[:, num_obs:num_obs+3] = lin_vel
        self.privileged_obs_buf = torch.cat((self.obs_buf, self.base_lin_vel * self.obs_scales.lin_vel, domain_randomization_info, contact_mask), dim=-1)
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec
    def create_sim(self):
        """ Creates simulation, terrain and evironments
        """
        self.up_axis_idx = 2 # 2 for z, 1 for y -> adapt gravity accordingly
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs)
        if mesh_type=='plane':
            self._create_ground_plane()
        elif mesh_type=='heightfield':
            self._create_heightfield()
        elif mesh_type=='trimesh':
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        self._create_envs()

    def set_camera(self, position, lookat):
        """ Set camera position and direction
        """
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)


    def _process_rigid_shape_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the rigid shape properties of each environment.
            Called During environment creation.
            Base behavior: randomizes the friction of each environment

        Args:
            props (List[gymapi.RigidShapeProperties]): Properties of each shape of the asset
            env_id (int): Environment id

        Returns:
            [List[gymapi.RigidShapeProperties]]: Modified rigid shape properties
        """
        if self.cfg.domain_rand.randomize_friction:
            if env_id==0:
                # prepare friction randomization
                friction_range = self.cfg.domain_rand.friction_range
                self.friction_coeffs = torch_rand_float(friction_range[0], friction_range[1], (self.num_envs, 1), device=self.device)

            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]
        
        if self.cfg.domain_rand.randomize_restitution:
            if env_id==0:
                # prepare friction randomization
                restitution_range = self.cfg.domain_rand.restitution_range
                self.restitution_coeffs = torch_rand_float(restitution_range[0], restitution_range[1], (self.num_envs, 1), device=self.device)

            for s in range(len(props)):
                props[s].restitution = self.restitution_coeffs[env_id]
        return props

    def _process_dof_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the DOF properties of each environment.
            Called During environment creation.
            Base behavior: stores position, velocity and torques limits defined in the URDF

        Args:
            props (numpy.array): Properties of each DOF of the asset
            env_id (int): Environment id

        Returns:
            [numpy.array]: Modified DOF properties
        """
        if env_id==0:
            self.dof_pos_limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.soft_dof_pos_limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            for i in range(len(props)):
                # safety 硬限制已移除：直接使用 URDF 原始限位，超限由 rewards 的 soft_* 软限制惩罚
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item()

            # soft limits：软区间另存（0.9 倍 URDF 区间），dof_pos_limits 保持原始值
            m = (self.dof_pos_limits[:, 0] + self.dof_pos_limits[:, 1]) / 2
            r = self.dof_pos_limits[:, 1] - self.dof_pos_limits[:, 0]
            self.soft_dof_pos_limits[:, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
            self.soft_dof_pos_limits[:, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        
         # randomization of the motor zero calibration for real machine
        if self.cfg.domain_rand.randomize_motor_zero_offset:
            self.motor_zero_offsets[env_id, :] = torch_rand_float(self.cfg.domain_rand.motor_zero_offset_range[0], self.cfg.domain_rand.motor_zero_offset_range[1], (1,self.num_actions), device=self.device)
        
        # randomization of the motor pd gains
        if self.cfg.domain_rand.randomize_pd_gains:
            self.p_gains_multiplier[env_id, :] = torch_rand_float(self.cfg.domain_rand.stiffness_multiplier_range[0], self.cfg.domain_rand.stiffness_multiplier_range[1], (1,self.num_actions), device=self.device)
            self.d_gains_multiplier[env_id, :] =  torch_rand_float(self.cfg.domain_rand.damping_multiplier_range[0], self.cfg.domain_rand.damping_multiplier_range[1], (1,self.num_actions), device=self.device)
            self.torques_multiplier[env_id, :] = torch_rand_float(self.cfg.domain_rand.torque_multiplier_range[0], self.cfg.domain_rand.torque_multiplier_range[1], (1,self.num_actions), device=self.device)
        
        # randomization of the motor frictions in issac gym 
        if self.cfg.domain_rand.randomize_joint_friction:                      
            self.joint_friction_coeffs[env_id, 0] = torch_rand_float(self.cfg.domain_rand.joint_friction_range[0], self.cfg.domain_rand.joint_friction_range[1], (1, 1), device=self.device)
        
        # randomization of the motor dampings in issac gym
        if self.cfg.domain_rand.randomize_joint_damping:
            self.joint_damping_coeffs[env_id, 0] = torch_rand_float(self.cfg.domain_rand.joint_damping_range[0], self.cfg.domain_rand.joint_damping_range[1], (1, 1), device=self.device)
        
        # mjlab Go2 分关节 armature：hip/thigh vs calf；可选整体缩放随机
        armature_scale = 1.0
        if self.cfg.domain_rand.randomize_joint_armature:
            armature_scale = torch_rand_float(
                self.cfg.domain_rand.joint_armature_range[0],
                self.cfg.domain_rand.joint_armature_range[1],
                (1, 1),
                device=self.device,
            ).item()
            self.joint_armatures[env_id, 0] = armature_scale
        else:
            self.joint_armatures[env_id, 0] = self.cfg.asset.armature_hip

        for i in range(len(props)):
             props["friction"][i] = self.joint_friction_coeffs[env_id, 0]
             props["damping"][i]  = self.joint_damping_coeffs[env_id, 0]
             if "calf" in self.dof_names[i]:
                 props["armature"][i] = self.cfg.asset.armature_calf * armature_scale
             else:
                 props["armature"][i] = self.cfg.asset.armature_hip * armature_scale

        return props
    def _process_rigid_body_props(self, props, env_id):
        # randomize base mass
        if self.cfg.domain_rand.randomize_base_mass:
            self.added_base_masses[env_id, 0] = torch_rand_float(self.cfg.domain_rand.added_base_mass_range[0], self.cfg.domain_rand.added_base_mass_range[1], (1, 1), device=self.device)
            props[0].mass += self.added_base_masses[env_id, 0]

        # randomize link masses
        if self.cfg.domain_rand.randomize_link_mass:
            self.multiplied_link_masses_ratio[env_id, :] = torch_rand_float(self.cfg.domain_rand.multiplied_link_mass_range[0], self.cfg.domain_rand.multiplied_link_mass_range[1], (1, self.num_bodies-1), device=self.device)
    
            for i in range(1, len(props)):
                props[i].mass *= self.multiplied_link_masses_ratio[env_id,i-1]

        # randomize base com
        if self.cfg.domain_rand.randomize_base_com:
            self.added_base_com[env_id,:] = torch_rand_float(self.cfg.domain_rand.added_base_com_range[0], self.cfg.domain_rand.added_base_com_range[1], (1, 3), device=self.device)
            props[0].com += gymapi.Vec3(self.added_base_com[env_id, 0], self.added_base_com[env_id, 1],
                                    self.added_base_com[env_id, 2])
        return props

    def _post_physics_step_callback(self):
        """ Callback called before computing terminations, rewards, and observations
            Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
        """
        # 
        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt)==0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)
        if self.cfg.commands.heading_command:
            forward = quat_apply(self.base_quat, self.forward_vec)
            heading = torch.atan2(forward[:, 1], forward[:, 0])
            self.commands[:, 2] = torch.clip(0.5*wrap_to_pi(self.commands[:, 3] - heading), -1., 1.)

        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
        self.measured_feet_heights = self._get_feet_heights()
        # 每 env 独立错峰的速度冲量推扰（含起身保护期）
        if self.cfg.domain_rand.push_robots:
            self._update_push_robots()
        # 持续外力 / 倾覆力矩状态机（每个控制步更新一次）
        if getattr(self.cfg.domain_rand, 'persistent_disturbance', False):
            self._update_persistent_disturbance()

    def _resample_commands(self, env_ids):
        """按 stand_command 用四足 / 双足两套速度范围重采样命令。"""
        if len(env_ids) == 0:
            return

        # stand_command ∈ {-1=handstand, 0=四足, 1=legstand}，先定模式再采速度
        # fixed_stand_command 非 None 时锁定模式（stage1 只练后腿站立），不再随机
        fixed = getattr(self.cfg.commands, 'fixed_stand_command', None)
        if fixed is None:
            self.stand_command[env_ids] = torch.randint(
                0, 3, (len(env_ids), 1), device=self.device, dtype=torch.long
            ).float() - 1.0
        else:
            self.stand_command[env_ids] = float(fixed)
        cmd = self.stand_command[env_ids].squeeze(-1)
        quad_ids = env_ids[cmd == 0]
        hand_ids = env_ids[cmd != 0]

        self._sample_vel_commands(quad_ids, self.command_ranges_quad)
        self._sample_vel_commands(hand_ids, self.command_ranges_hand)

        all_zero_mask = torch.rand(len(env_ids), device=self.device) < 0.10
        self.commands[env_ids[all_zero_mask]] = 0.0

        xy_zero_mask = torch.rand(len(env_ids), device=self.device) > 0.9
        self.commands[env_ids[xy_zero_mask], :2] = 0.0
        self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.1).unsqueeze(1)

        # 后腿站立：小 yaw 死区 + 额外提高「全零命令」采样比例，让零速站稳有足够训练样本
        hs_mask = cmd == -1
        yaw_db = getattr(self.cfg.commands, 'yaw_deadband_handstand', 0.0)
        if yaw_db > 0:
            small_yaw = hs_mask & (torch.abs(self.commands[env_ids, 2]) < yaw_db)
            self.commands[env_ids[small_yaw], 2] = 0.0
        p_zero = getattr(self.cfg.commands, 'zero_cmd_prob_handstand', 0.0)
        if p_zero > 0:
            extra_zero = hs_mask & (torch.rand(len(env_ids), device=self.device) < p_zero)
            self.commands[env_ids[extra_zero], :3] = 0.0

    def _handstand_zero_cmd_mask(self):
        """后腿站立模式（stand_command=-1）且速度命令为零。"""
        lin_th = getattr(self.cfg.commands, 'zero_cmd_lin_thresh', 0.05)
        yaw_th = getattr(self.cfg.commands, 'zero_cmd_yaw_thresh', 0.05)
        zero = (torch.norm(self.commands[:, :2], dim=1) < lin_th) & (torch.abs(self.commands[:, 2]) < yaw_th)
        return zero & (self.stand_command.squeeze(-1) == -1)

    def _update_heading(self):
        """大俯仰连续左轴水平航向角：将机身左轴 +y_body=(0,1,0) 旋转到世界系，
        水平面内正前方恰为其顺时针旋转 90°：(left_y, -left_x)，故 yaw = atan2(-left_x, left_y)。
        在非侧翻工作域内对任意俯仰角 θ ∈ [-180°, +180°]（四足 0°、起身过渡、后腿竖直 -90°、
        微后仰 -95°、前腿倒立 +84°）均连续无跳变，消除欧拉角 ±90° 处万向节死锁与分支翻转。"""
        left_w = quat_apply(self.base_quat, self.left_vec)
        self.heading_yaw = torch.atan2(-left_w[:, 0], left_w[:, 1])

    def _gravity_orientation_reward(self, pitch_target, sigma):
        """重力投影向量跟踪（Li et al. ICRA2024 / MuJoCo Playground）：
        目标俯仰 p（本仓库约定正 p 低头）对应机体系重力 g* = (sin p, 0, -cos p)。
        小角度下 ||g-g*||^2 ≈ 角度误差^2，与原欧拉版 sigma 尺度一致，但跨越 ±90° 连续无跳变。"""
        g_t = torch.tensor([np.sin(pitch_target), 0.0, -np.cos(pitch_target)], device=self.device)
        err = torch.sum(torch.square(self.projected_gravity - g_t), dim=1)
        return torch.exp(-err / sigma)

    def _sample_vel_commands(self, env_ids, ranges):
        """用给定 ranges 采样线速度 / 角速度（或 heading）。"""
        if len(env_ids) == 0:
            return
        self.commands[env_ids, 0] = torch_rand_float(
            ranges["lin_vel_x"][0], ranges["lin_vel_x"][1], (len(env_ids), 1), device=self.device
        ).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(
            ranges["lin_vel_y"][0], ranges["lin_vel_y"][1], (len(env_ids), 1), device=self.device
        ).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(
                ranges["heading"][0], ranges["heading"][1], (len(env_ids), 1), device=self.device
            ).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(
                ranges["ang_vel_yaw"][0], ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device
            ).squeeze(1)

    def _compute_torques(self, actions):
        """ Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller, or directly as scaled torques.
            [NOTE]: torques must have the same dimension as the number of DOFs, even if some DOFs are not actuated.

        Args:
            actions (torch.Tensor): Actions

        Returns:
            [torch.Tensor]: Torques sent to the simulation
        """
        actions_scaled = actions * self.cfg.control.action_scale
        p_gains = self.p_gains * self.p_gains_multiplier
        d_gains = self.d_gains * self.d_gains_multiplier
        torques = p_gains * (actions_scaled + self.default_dof_pos - self.dof_pos + self.motor_zero_offsets) - d_gains * self.dof_vel
        torques *= self.torques_multiplier
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _reset_dofs(self, env_ids):
        """ Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
            关节角度设置为0.5 15 倍的默认关节角度。速度设置为0
        """
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dof), device=self.device)
        self.dof_vel[env_ids] = 0.

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
    def _reset_root_states(self, env_ids):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
            根节点位置设置 平地就默认位置，随机地形就要随机位置 线速度，角速度随机 -0.5 0.5
        """
        # base position
        if self.custom_origins:#平地就不是，随机地形就要随机位置
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, :2] += torch_rand_float(-1., 1., (len(env_ids), 2), device=self.device) # xy position within 1m of the center
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        # base velocities
        self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6), device=self.device) # [7:10]: lin vel, [10:13]: ang vel
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    # ------------------------------------------------------------------
    # 平地强抗扰：瞬时速度冲量 + 持续外力/倾覆力矩 + 渐进课程
    # ------------------------------------------------------------------
    def _seconds_to_steps(self, seconds):
        """把秒数换算为控制步数（至少 0；正数至少 1 步）。"""
        seconds = float(seconds)
        if seconds <= 0.0:
            return 0
        return max(1, int(round(seconds / self.dt)))

    def _sample_countdown_steps(self, range_s, shape):
        """按 [lo_s, hi_s] 秒范围采样随机整数步数（用于每 env 独立错峰）。"""
        lo_s, hi_s = float(range_s[0]), float(range_s[1])
        if hi_s < lo_s:
            lo_s, hi_s = hi_s, lo_s
        lo = max(1, int(round(lo_s / self.dt)))
        hi = max(lo, int(round(hi_s / self.dt)))
        if hi <= lo:
            return torch.full(shape, lo, dtype=torch.long, device=self.device)
        return torch.randint(lo, hi + 1, shape, dtype=torch.long, device=self.device)

    def _init_disturbance_buffers(self):
        """初始化抗扰状态机缓冲区。拆成独立 helper 便于纯 CPU 单元测试。"""
        dr = self.cfg.domain_rand
        push_range = getattr(dr, 'push_interval_range_s',
                             [getattr(dr, 'push_interval_s', 6.0)] * 2)
        idle_range = getattr(dr, 'disturbance_interval_range_s', [4.0, 8.0])
        self.push_countdown = self._sample_countdown_steps(push_range, (self.num_envs,))
        self.disturbance_idle_steps = self._sample_countdown_steps(idle_range, (self.num_envs,))
        self.disturbance_active_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device)
        self.disturbance_forces = torch.zeros(
            self.num_envs, self.num_bodies, 3, dtype=torch.float32,
            device=self.device).contiguous()
        self.disturbance_torques = torch.zeros(
            self.num_envs, self.num_bodies, 3, dtype=torch.float32,
            device=self.device).contiguous()

    def _get_disturbance_scale(self) -> float:
        """抗扰课程缩放：start → 1.0 线性爬坡。"""
        dr = self.cfg.domain_rand
        if not getattr(dr, 'disturbance_curriculum', False):
            return 1.0
        start = float(getattr(dr, 'disturbance_curriculum_start_scale', 1.0))
        ramp_steps = max(1, int(getattr(dr, 'disturbance_curriculum_ramp_steps', 1)))
        progress = min(1.0, max(0.0, float(self.common_step_counter) / float(ramp_steps)))
        return start + (1.0 - start) * progress

    def _update_push_robots(self):
        """每控制步推进的错峰瞬时冲量推扰。"""
        dr = self.cfg.domain_rand
        grace_steps = self._seconds_to_steps(getattr(dr, 'push_grace_s', 0.0))
        eligible = self.episode_length_buf >= grace_steps
        # 保护期内不扣减、不触发
        self.push_countdown[eligible] -= 1
        due_ids = ((self.push_countdown <= 0) & eligible).nonzero(as_tuple=False).flatten()
        if due_ids.numel() == 0:
            return
        self._push_robots(due_ids)
        push_range = getattr(dr, 'push_interval_range_s',
                             [getattr(dr, 'push_interval_s', 6.0)] * 2)
        self.push_countdown[due_ids] = self._sample_countdown_steps(
            push_range, (due_ids.numel(),))

    def _push_robots(self, env_ids=None):
        """随机速度冲量推扰（兼容无参调用）。

        additive 模式在现有基座速度上 += 叠加并做数值保护 clamp；overwrite 模式
        保留旧行为（直接覆写）。仅调用一次 set_actor_root_state_tensor[_indexed]。
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long).flatten()
        if env_ids.numel() == 0:
            return

        dr = self.cfg.domain_rand
        n = env_ids.numel()
        scale = self._get_disturbance_scale()
        max_xy = float(getattr(dr, 'max_push_vel_xy', 0.4)) * scale
        max_x_biped = float(getattr(dr, 'max_push_vel_x_biped', max_xy)) * scale
        max_y_biped = float(getattr(dr, 'max_push_vel_y_biped', max_xy)) * scale
        max_ang = float(getattr(dr, 'max_push_ang_vel', 0.4)) * scale

        is_biped = (self.stand_command[env_ids].squeeze(-1) != 0)
        quad = ~is_biped
        dv_x = torch.zeros(n, dtype=torch.float, device=self.device)
        dv_y = torch.zeros(n, dtype=torch.float, device=self.device)
        if quad.any():
            m = int(quad.sum().item())
            dv_x[quad] = torch_rand_float(-max_xy, max_xy, (m, 1), device=self.device).squeeze(-1)
            dv_y[quad] = torch_rand_float(-max_xy, max_xy, (m, 1), device=self.device).squeeze(-1)
        if is_biped.any():
            m = int(is_biped.sum().item())
            dv_x[is_biped] = torch_rand_float(-max_x_biped, max_x_biped, (m, 1), device=self.device).squeeze(-1)
            dv_y[is_biped] = torch_rand_float(-max_y_biped, max_y_biped, (m, 1), device=self.device).squeeze(-1)
        dw = torch_rand_float(-max_ang, max_ang, (n, 3), device=self.device)

        if str(getattr(dr, 'push_mode', 'additive')).lower() == 'overwrite':
            # 旧覆写兼容模式
            self.root_states[env_ids, 7:9] = torch.stack((dv_x, dv_y), dim=1)
            self.root_states[env_ids, 10:13] = dw
        else:
            # additive：在现有速度上叠加，并限制极端叠加飞出
            self.root_states[env_ids, 7:9] += torch.stack((dv_x, dv_y), dim=1)
            self.root_states[env_ids, 10:13] += dw
            self.root_states[env_ids, 7:9] = torch.clamp(
                self.root_states[env_ids, 7:9], -2.5, 2.5)
            self.root_states[env_ids, 10:13] = torch.clamp(
                self.root_states[env_ids, 10:13], -4.0, 4.0)

        # 关键修复：一次性写回，绝不连调两次
        if n == self.num_envs:
            self.gym.set_actor_root_state_tensor(
                self.sim, gymtorch.unwrap_tensor(self.root_states))
        else:
            env_ids_int32 = env_ids.to(dtype=torch.int32)
            self.gym.set_actor_root_state_tensor_indexed(
                self.sim,
                gymtorch.unwrap_tensor(self.root_states),
                gymtorch.unwrap_tensor(env_ids_int32),
                n,
            )

    def _update_persistent_disturbance(self):
        """持续外力/力矩状态机：每个控制步推进一次倒计时并触发到期扰动。"""
        if not getattr(self.cfg.domain_rand, 'persistent_disturbance', False):
            return
        dr = self.cfg.domain_rand
        base = self.base_body_index
        grace_steps = self._seconds_to_steps(getattr(dr, 'disturbance_grace_s', 0.0))
        interval_range = getattr(dr, 'disturbance_interval_range_s', [4.0, 8.0])

        active_mask = self.disturbance_active_steps > 0
        if torch.any(active_mask):
            self.disturbance_active_steps[active_mask] -= 1
            done = active_mask & (self.disturbance_active_steps <= 0)
            if torch.any(done):
                self.disturbance_active_steps[done] = 0
                self.disturbance_forces[done, base, :] = 0.0
                self.disturbance_torques[done, base, :] = 0.0
                self.disturbance_idle_steps[done] = self._sample_countdown_steps(
                    interval_range, (int(done.sum().item()),))

        idle_mask = (self.disturbance_active_steps == 0) & \
                    (self.episode_length_buf >= grace_steps)
        self.disturbance_idle_steps[idle_mask] -= 1
        trigger_ids = ((self.disturbance_idle_steps <= 0) & idle_mask).nonzero(
            as_tuple=False).flatten()
        if trigger_ids.numel() == 0:
            return

        n = trigger_ids.numel()
        dur_range = getattr(dr, 'disturbance_duration_range_s', [0.25, 0.60])
        self.disturbance_active_steps[trigger_ids] = self._sample_countdown_steps(
            dur_range, (n,))
        # 先清空整批（确保非 base body 恒为 0），再只写 base body
        self.disturbance_forces[trigger_ids] = 0.0
        self.disturbance_torques[trigger_ids] = 0.0

        probs = torch.tensor(
            getattr(dr, 'disturbance_mode_probs', [0.6, 0.2, 0.2]),
            dtype=torch.float, device=self.device)
        probs = probs / probs.sum()
        # mode: 0=仅外力, 1=仅力矩, 2=外力+力矩
        mode = torch.multinomial(probs, n, replacement=True)

        scale = self._get_disturbance_scale()
        is_biped = (self.stand_command[trigger_ids].squeeze(-1) != 0)
        quad = ~is_biped
        fx = torch.zeros(n, dtype=torch.float, device=self.device)
        fy = torch.zeros(n, dtype=torch.float, device=self.device)
        fz = torch.zeros(n, dtype=torch.float, device=self.device)
        mx = torch.zeros(n, dtype=torch.float, device=self.device)
        my = torch.zeros(n, dtype=torch.float, device=self.device)

        if quad.any():
            m = int(quad.sum().item())
            lim_xy = float(getattr(dr, 'disturbance_force_xy_quad', 55.0)) * scale
            lim_z = float(getattr(dr, 'disturbance_force_z_quad', 15.0)) * scale
            lim_t = float(getattr(dr, 'disturbance_torque_xy_quad', 15.0)) * scale
            fx[quad] = torch_rand_float(-lim_xy, lim_xy, (m, 1), device=self.device).squeeze(-1)
            fy[quad] = torch_rand_float(-lim_xy, lim_xy, (m, 1), device=self.device).squeeze(-1)
            fz[quad] = torch_rand_float(-lim_z, lim_z, (m, 1), device=self.device).squeeze(-1)
            mx[quad] = torch_rand_float(-lim_t, lim_t, (m, 1), device=self.device).squeeze(-1)
            my[quad] = torch_rand_float(-lim_t, lim_t, (m, 1), device=self.device).squeeze(-1)
        if is_biped.any():
            m = int(is_biped.sum().item())
            lim_x = float(getattr(dr, 'disturbance_force_x_biped', 45.0)) * scale
            lim_y = float(getattr(dr, 'disturbance_force_y_biped', 45.0)) * scale
            lim_z = float(getattr(dr, 'disturbance_force_z_biped', 10.0)) * scale
            lim_mx = float(getattr(dr, 'disturbance_torque_x_biped', 18.0)) * scale
            lim_my = float(getattr(dr, 'disturbance_torque_y_biped', 20.0)) * scale
            fx[is_biped] = torch_rand_float(-lim_x, lim_x, (m, 1), device=self.device).squeeze(-1)
            fy[is_biped] = torch_rand_float(-lim_y, lim_y, (m, 1), device=self.device).squeeze(-1)
            fz[is_biped] = torch_rand_float(-lim_z, lim_z, (m, 1), device=self.device).squeeze(-1)
            mx[is_biped] = torch_rand_float(-lim_mx, lim_mx, (m, 1), device=self.device).squeeze(-1)
            my[is_biped] = torch_rand_float(-lim_my, lim_my, (m, 1), device=self.device).squeeze(-1)

        force_on = (mode != 1).float()
        torque_on = (mode != 0).float()
        self.disturbance_forces[trigger_ids, base, 0] = fx * force_on
        self.disturbance_forces[trigger_ids, base, 1] = fy * force_on
        self.disturbance_forces[trigger_ids, base, 2] = fz * force_on
        self.disturbance_torques[trigger_ids, base, 0] = mx * torque_on
        self.disturbance_torques[trigger_ids, base, 1] = my * torque_on
        self.disturbance_torques[trigger_ids, base, 2] = 0.0

    def _apply_persistent_disturbance(self):
        """每个物理子步施力：必须使用 ENV_SPACE（世界/环境系）。"""
        if not getattr(self.cfg.domain_rand, 'persistent_disturbance', False):
            return
        if not torch.any(self.disturbance_active_steps > 0):
            return
        self.gym.apply_rigid_body_force_tensors(
            self.sim,
            gymtorch.unwrap_tensor(self.disturbance_forces),
            gymtorch.unwrap_tensor(self.disturbance_torques),
            gymapi.ENV_SPACE,
        )

    def _reset_disturbance_idx(self, env_ids):
        """Reset 时立即清理抗扰状态并重新随机化倒计时。"""
        if env_ids is None:
            return
        env_ids = env_ids.to(device=self.device, dtype=torch.long).flatten()
        if env_ids.numel() == 0:
            return
        dr = self.cfg.domain_rand
        self.disturbance_active_steps[env_ids] = 0
        self.disturbance_forces[env_ids] = 0.0
        self.disturbance_torques[env_ids] = 0.0
        push_range = getattr(dr, 'push_interval_range_s',
                             [getattr(dr, 'push_interval_s', 6.0)] * 2)
        idle_range = getattr(dr, 'disturbance_interval_range_s', [4.0, 8.0])
        self.push_countdown[env_ids] = self._sample_countdown_steps(
            push_range, (env_ids.numel(),))
        self.disturbance_idle_steps[env_ids] = self._sample_countdown_steps(
            idle_range, (env_ids.numel(),))

    def _update_terrain_curriculum(self, env_ids):
        """ Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return
        distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
        # robots that walked far enough progress to harder terains
        move_up = distance > self.terrain.env_length / 2
        # robots that walked less than half of their required distance go to simpler terrains
        move_down = (distance < torch.norm(self.commands[env_ids, :2], dim=1)*self.max_episode_length_s*0.5) * ~move_up
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        # Robots that solve the last level are sent to a random one
        self.terrain_levels[env_ids] = torch.where(self.terrain_levels[env_ids]>=self.max_terrain_level,
                                                   torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
                                                   torch.clip(self.terrain_levels[env_ids], 0)) # (the minumum level is zero)
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
    
    def update_command_curriculum(self, env_ids):
        """ Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # If the tracking reward is above 80% of the maximum, increase the range of commands
        if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length > 0.8 * self.reward_scales["tracking_lin_vel"]:
            self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - 0.5, -self.cfg.commands.max_curriculum, 0.)
            self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + 0.5, 0., self.cfg.commands.max_curriculum)


    def _get_noise_scale_vec(self, cfg):
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[0:3] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[3:6] = noise_scales.gravity * noise_level
        noise_vec[6:9] = 0. # commands
        noise_vec[9:21] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[21:33] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        noise_vec[33:45] = 0. # previous actions
        noise_vec[45:53] = 0. # 分腿相位 sin/cos（不加噪）
        noise_vec[53:54] = 0. # stand_command
        return noise_vec

    #----------------------------------------
    def _init_buffers(self):
        """ Initialize torch tensors which will contain simulation states and processed quantities
        """
        # get gym GPU state tensors
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_states[:, 3:7]
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3) # shape: num_envs, num_bodies, xyz axis
        self.rigid_state = gymtorch.wrap_tensor(rigid_body_state).view(self.num_envs, self.num_bodies, 13)

        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3) # shape: num_envs, num_bodies, xyz axis
        _fixed_stand = getattr(self.cfg.commands, 'fixed_stand_command', None)
        self.stand_command=torch.full((self.num_envs,1), 0. if _fixed_stand is None else float(_fixed_stand),
                                      dtype=torch.float, device=self.device)
        self.feet_pos = self.rigid_state[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_state[:, self.feet_indices, 7:10]
        self.front_feet_pos = self.rigid_state[:, self.front_foot_indices, 0:3]
        self.rear_feet_pos = self.rigid_state[:, self.rear_foot_indices, 0:3]
        self.rear_feet_vel = self.rigid_state[:, self.rear_foot_indices, 7:10]
        # initialize some data used later on
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.left_vec = to_torch([0., 1., 0.], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        # HIMLoco 式 action delay
        self.delayed_actions = torch.zeros(self.num_envs, self.cfg.control.decimation, self.num_actions, device=self.device)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False) # x vel, y vel, yaw vel, heading
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False,) # TODO change this
        self.last_contacts_all = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device, requires_grad=False)
        # 对角小跑相位偏移 FL, FR, RL, RR
        self.gait_offsets = torch.tensor(
            getattr(self.cfg.rewards, 'gait_offsets', [0.0, 0.5, 0.5, 0.0]),
            dtype=torch.float, device=self.device, requires_grad=False)
        self.phase = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.leg_phase = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)
        self.is_stance = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device, requires_grad=False)
        self.contact_filt = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device, requires_grad=False)
        self.heading_yaw = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self._update_gait()
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
            self.measured_heights = self._get_heights()
        else:
            self.measured_heights = 0
        self.base_height_points = self._init_base_height_points()
        self.feet_height_points = self._init_feet_height_points()
        self.measured_feet_heights = self._get_feet_heights()
        self.base_euler_xyz = get_euler_xyz_tensor(self.base_quat)
        self._update_heading()
        # DreamWaQ history / previous privileged
        self.obs_hist_buf = torch.zeros(self.num_envs, self.cfg.env.num_history_obs, dtype=torch.float, device=self.device)
        self.prev_privileged_obs_buf = torch.zeros_like(self.privileged_obs_buf)
        # joint positions offsets and PD gains
        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            self.default_dof_pos[i] = self.cfg.init_state.default_joint_angles[name]
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.
                self.d_gains[i] = 0.
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)

        # 前腿"自然下垂"目标位姿（handstand 站立时前腿指向下方），(1, 6) 对应 [FL_hip,FL_thigh,FL_calf,FR_hip,FR_thigh,FR_calf]
        self.handstand_front_dof_target = torch.tensor(
            self.cfg.rewards.handstand_front_dof_target, dtype=torch.float, device=self.device
        ).unsqueeze(0)

        # 抗扰状态缓冲区（每 env 独立倒计时，天然错峰）
        self._init_disturbance_buffers()

    def _prepare_reward_function(self):
        """ Prepares a list of reward functions, whcih will be called to compute the total reward.
            Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale==0:
                self.reward_scales.pop(key) 
            else:
                self.reward_scales[key] *= self.dt
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name=="termination":
                continue
            self.reward_names.append(name)
            name = '_reward_' + name
            self.reward_functions.append(getattr(self, name))

        # reward episode sums
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}

    def _create_ground_plane(self):
        """ Adds a ground plane to the simulation, sets friction and restitution based on the cfg.
        """
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)
    
    def _create_heightfield(self):
        """ Adds a heightfield terrain to the simulation, sets parameters based on the cfg.
        """
        hf_params = gymapi.HeightFieldParams()
        hf_params.column_scale = self.terrain.cfg.horizontal_scale
        hf_params.row_scale = self.terrain.cfg.horizontal_scale
        hf_params.vertical_scale = self.terrain.cfg.vertical_scale
        hf_params.nbRows = self.terrain.tot_cols
        hf_params.nbColumns = self.terrain.tot_rows 
        hf_params.transform.p.x = -self.terrain.cfg.border_size 
        hf_params.transform.p.y = -self.terrain.cfg.border_size
        hf_params.transform.p.z = 0.0
        hf_params.static_friction = self.cfg.terrain.static_friction
        hf_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        hf_params.restitution = self.cfg.terrain.restitution

        self.gym.add_heightfield(self.sim, self.terrain.heightsamples, hf_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def _create_trimesh(self):
        """ Adds a triangle mesh terrain to the simulation, sets parameters based on the cfg.
        # """
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]

        tm_params.transform.p.x = -self.terrain.cfg.border_size 
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'), self.terrain.triangles.flatten(order='C'), tm_params)   
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def _create_envs(self):
        """ Creates environments:
             1. loads the robot URDF/MJCF asset,
             2. For each environment
                2.1 creates the environment, 
                2.2 calls DOF and Rigid shape properties callbacks,
                2.3 create actor with these properties and add them to the env
             3. Store indices of different bodies of the robot
        """
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        # save body names from the asset
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        penalized_contact_names = [s for s in body_names if s not in feet_names]
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])

        front_feet=[]
        for name in self.cfg.asset.front_feet:
            front_feet.extend([s for s in body_names if name in s])

        rear_feet=[]
        for name in self.cfg.asset.rear_feet:
            rear_feet.extend([s for s in body_names if name in s])
               
        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        self.joint_friction_coeffs = torch.ones(self.num_envs, 1, dtype=torch.float, device=self.device,requires_grad=False)

        self.joint_damping_coeffs = torch.ones(self.num_envs, 1, dtype=torch.float, device=self.device,requires_grad=False)

        self.joint_armatures = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device,requires_grad=False)  
            
        self.torques_multiplier = torch.ones(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.motor_zero_offsets = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.added_base_masses = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)
        self.added_base_com = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
        self.multiplied_link_masses_ratio = torch.ones(self.num_envs, self.num_bodies-1, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains_multiplier = torch.ones(self.num_envs,self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains_multiplier = torch.ones(self.num_envs,self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)

        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.envs = []
        self.env_frictions = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=self.device)

        self.body_mass = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=self.device, requires_grad=False)
        body_masses_list = []
        body_coms_list = []
        for i in range(self.num_envs):
            # create env instance
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2,1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)
                
            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, self.cfg.asset.name, i, self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            body_props = self._process_rigid_body_props(body_props, i)
            body_masses_list.append([p.mass for p in body_props])
            body_coms_list.append([[p.com.x, p.com.y, p.com.z] for p in body_props])
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        # 每个 env 各连杆质量与局部质心偏移（含 domain rand），用于精确计算整机世界系质心
        self.body_masses = torch.tensor(body_masses_list, dtype=torch.float, device=self.device)
        self.body_local_coms = torch.tensor(body_coms_list, dtype=torch.float, device=self.device)
        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i])

        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])

        self.front_foot_indices = torch.zeros(len(front_feet), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(front_feet)):
            self.front_foot_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], front_feet[i])

        self.rear_foot_indices = torch.zeros(len(rear_feet), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(rear_feet)):
            self.rear_foot_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], rear_feet[i])

        # 基座刚体索引：持续外力/力矩只作用于 base body
        base_handle = self.gym.find_actor_rigid_body_handle(
            self.envs[0], self.actor_handles[0], "base")
        self.base_body_index = int(base_handle) if base_handle >= 0 else 0

    def _get_env_origins(self):
        """ Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
            Otherwise create a grid.
        """
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.custom_origins = True
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # put robots at the origins defined by the terrain
            max_init_level = self.cfg.terrain.max_init_terrain_level
            if not self.cfg.terrain.curriculum: max_init_level = self.cfg.terrain.num_rows - 1
            self.terrain_levels = torch.randint(0, max_init_level+1, (self.num_envs,), device=self.device)
            self.terrain_types = torch.div(torch.arange(self.num_envs, device=self.device), (self.num_envs/self.cfg.terrain.num_cols), rounding_mode='floor').to(torch.long)
            self.max_terrain_level = self.cfg.terrain.num_rows
            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
        else:
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # create a grid of robots
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
            self.env_origins[:, 2] = 0.

    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.command_ranges_quad = class_to_dict(self.cfg.commands.ranges_quad)
        self.command_ranges_hand = class_to_dict(self.cfg.commands.ranges_hand)
        self.command_ranges = self.command_ranges_quad  # curriculum 兼容
        if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
            self.cfg.terrain.curriculum = False
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)

        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)

    def _draw_debug_vis(self):
        """ Draws visualizations for dubugging (slows down simulation a lot).
            Default behaviour: draws height measurement points
        """
        # draw height lines
        if not self.terrain.cfg.measure_heights:
            return
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
        for i in range(self.num_envs):
            base_pos = (self.root_states[i, :3]).cpu().numpy()
            heights = self.measured_heights[i].cpu().numpy()
            height_points = quat_apply_yaw(self.base_quat[i].repeat(heights.shape[0]), self.height_points[i]).cpu().numpy()
            for j in range(heights.shape[0]):
                x = height_points[j, 0] + base_pos[0]
                y = height_points[j, 1] + base_pos[1]
                z = heights[j]
                sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)
        self._draw_debug_feet_vis()

    def _draw_debug_feet_vis(self):
        """Draw feet local height sample points (magenta)."""
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 0, 1))
        for i in range(self.num_envs):
            for fi in range(len(self.feet_indices)):
                base_pos = (self.feet_pos[i, fi, :3]).cpu().numpy()
                heights = self.measured_feet_heights[fi][i].cpu().numpy()
                height_points = quat_apply_yaw(
                    self.base_quat[i].repeat(heights.shape[0]), self.feet_height_points[i]
                ).cpu().numpy()
                for j in range(heights.shape[0]):
                    x = height_points[j, 0] + base_pos[0]
                    y = height_points[j, 1] + base_pos[1]
                    z = heights[j]
                    sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                    gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)

    def _init_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_height_points, 3)
        """
        y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def _get_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_height_points), self.height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_height_points), self.height_points) + (self.root_states[:, :3]).unsqueeze(1)

        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale

    def _init_base_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_base_height_points, 3)
        """
        y = torch.tensor([-0.06, -0.03, 0., 0.03, 0.06,], device=self.device, requires_grad=False)
        x = torch.tensor([ -0.06, -0.03, 0., 0.03, 0.06, ], device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_base_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_base_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def _get_base_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return self.root_states[:, 2].clone()
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_base_height_points), self.base_height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_base_height_points), self.base_height_points) + (self.root_states[:, :3]).unsqueeze(1)


        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)
        # heights = (heights1 + heights2 + heights3) / 3

        base_height =  heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
        base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - base_height, dim=1)

        return base_height

    def _init_feet_height_points(self):
        """ Returns points at which the height measurments are sampled around each foot (in yaw frame).

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_feet_points, 3)
        """
        y = torch.tensor([-0.05, 0.0, 0.05], device=self.device, requires_grad=False)
        x = torch.tensor([-0.05, 0.0, 0.05], device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_feet_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_feet_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def _get_feet_heights(self, env_ids=None):
        """ Samples terrain heights at a local grid around each foot.
            Points are offset by each foot position and rotated by the base yaw.
            (from AMP DreamWaQ f4e0141)

        Returns:
            [torch.Tensor]: (num_feet, num_envs, num_feet_points) terrain heights
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(len(self.feet_indices), self.num_envs, self.num_feet_points, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        feet_height = torch.zeros(len(self.feet_indices), self.num_envs, self.num_feet_points, device=self.device, requires_grad=False)
        for i in range(len(self.feet_indices)):
            if env_ids:
                points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_feet_points), self.feet_height_points[env_ids]) + (self.feet_pos[env_ids, i, :3]).unsqueeze(1)
            else:
                points = quat_apply_yaw(self.base_quat.repeat(1, self.num_feet_points), self.feet_height_points) + (self.feet_pos[:, i, :3]).unsqueeze(1)

            points += self.terrain.cfg.border_size
            points = (points / self.terrain.cfg.horizontal_scale).long()
            px = points[:, :, 0].view(-1)
            py = points[:, :, 1].view(-1)
            px = torch.clip(px, 0, self.height_samples.shape[0] - 2)
            py = torch.clip(py, 0, self.height_samples.shape[1] - 2)

            heights1 = self.height_samples[px, py]
            heights2 = self.height_samples[px + 1, py]
            heights3 = self.height_samples[px, py + 1]
            heights = torch.min(heights1, heights2)
            heights = torch.min(heights, heights3)
            feet_height[i] = heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale

        return feet_height

    #------------ reward functions----------------
    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.exp(-torch.abs(self.base_lin_vel[:, 0])*10)
    
    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.exp(-torch.norm(torch.abs(self.base_ang_vel[:, 1:3]), dim=1))


    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.abs(self.torques), dim=1)

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)
    
    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)
    
    def _reward_action_rate(self):
        # Penalize changes in actions
        return  torch.sum(torch.square(self.last_actions - self.actions), dim=1)
    
    def _reward_collision(self):
        # Penalize collisions on selected bodies
        return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)
    
    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf
    
    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.soft_dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos - self.soft_dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)

    def _tracking_vel_gate(self):
        """四足始终可拿速度跟踪奖；双足仅当相对目标 pitch 误差 < 30°。"""
        cmd = self.stand_command.squeeze(-1)
        is_quad = cmd == 0
        pitch = self.base_euler_xyz[:, 1]
        pitch_target = torch.where(
            cmd == -1,
            self.cfg.rewards.body_pitch_target_handstand,
            self.cfg.rewards.body_pitch_target_legstand,
        )
        biped_ok = torch.abs(pitch - pitch_target) < (30.0 * np.pi / 180.0)
        return (is_quad | biped_ok).float()

    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands
        yaw = self.heading_yaw  # 无奇异点朝向（原 base_euler_xyz[:,2] 在后腿站立越过 -90° 时翻转 180°）
        vx_heading = self.root_states[:, 7] * torch.cos(yaw) + self.root_states[:, 8] * torch.sin(yaw)
        vy_heading = -self.root_states[:, 7] * torch.sin(yaw) + self.root_states[:, 8] * torch.cos(yaw)
        vx_error = self.commands[:, 0] - vx_heading
        vy_error = self.commands[:, 1] - vy_heading
        # 四足和双足都跟踪 xy：双足侧向命令恒为 0，因此同时惩罚侧向漂移（零速度能停稳）
        lin_vel_error = torch.square(vx_error) + torch.square(vy_error)
        return torch.exp(-lin_vel_error / self.cfg.rewards.tracking_sigma) #* self._tracking_vel_gate()

    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands
        ang_vel_error = torch.square(self.commands[:, 2] - self.root_states[:, 12])
        return torch.exp(-ang_vel_error / self.cfg.rewards.tracking_sigma) #* self._tracking_vel_gate()

    def _reward_feet_contact_forces(self):
        # penalize high contact forces
        return torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) -  self.cfg.rewards.max_contact_force).clip(min=0.), dim=1)


    def _reward_body_orientation_quad(self):
        """四足姿态：roll≈0，pitch≈0。stand_command=0。"""
        roll_error = torch.square(self.base_euler_xyz[:, 0])
        pitch_error = torch.square(
            self.base_euler_xyz[:, 1] - self.cfg.rewards.body_pitch_target_quad
        )
        reward = torch.exp(
            -(roll_error + pitch_error) / self.cfg.rewards.body_orientation_sigma_quad
        )
        return reward * (self.stand_command.squeeze(-1) == 0).float()

    def _reward_body_orientation_handstand(self):
        """handstand：机身朝向 body_pitch_target_handstand（默认 -90°，后腿撑地竖直）。stand_command=-1。
        改用重力投影向量，修复欧拉角在 -90° 处的万向节死锁（越过竖直面 roll 跳 ±180° 导致奖励归零）。"""
        reward = self._gravity_orientation_reward(
            self.cfg.rewards.body_pitch_target_handstand,
            self.cfg.rewards.body_orientation_sigma_handstand,
        )
        return reward * (self.stand_command.squeeze(-1) == -1).float()

    def _reward_pitch_rate_handstand(self):
        """handstand：惩罚机身俯仰角速度²（限制起身速度，防止起太快后仰倒地）。stand_command=-1。"""
        rate = torch.square(self.base_ang_vel[:, 1])
        return rate * (self.stand_command.squeeze(-1) == -1).float()

    def _reward_body_orientation_legstand(self):
        """legstand：pitch≈+1.466（前腿撑、机身 x 朝下）。stand_command=1。重力投影版，无 +90° 奇异点。"""
        reward = self._gravity_orientation_reward(
            self.cfg.rewards.body_pitch_target_legstand,
            self.cfg.rewards.body_orientation_sigma_legstand,
        )
        return reward * (self.stand_command.squeeze(-1) == 1).float()

    def _reward_default_hip_pos(self):
        # Penalize hip joints that are far from the default position
        hip_dof_indice = [0, 3, 6, 9]
        return torch.sum(torch.square(self.dof_pos[:, hip_dof_indice] ), dim=-1)
    
    def _reward_gait_quad(self):
        """四足：四腿 contact 与 is_stance 一致比例。stand_command=0。"""
        reward = torch.where(self.contact_filt == self.is_stance, 1.0, 0.0)
        return reward.mean(dim=1) * (self.stand_command.squeeze(-1) == 0).float()

    def _reward_gait_handstand(self):
        """handstand：后腿 RL/RR 与相位一致比例。stand_command=-1。"""
        reward = torch.where(self.contact_filt[:, 2:4] == self.is_stance[:, 2:4], 1.0, 0.0)
        return reward.mean(dim=1) * (self.stand_command.squeeze(-1) == -1).float()

    def _reward_gait_legstand(self):
        """legstand：前腿 FL/FR 与相位一致比例。stand_command=1。"""
        reward = torch.where(self.contact_filt[:, :2] == self.is_stance[:, :2], 1.0, 0.0)
        return reward.mean(dim=1) * (self.stand_command.squeeze(-1) == 1).float()

    def _reward_base_height_quad(self):
        """四足期望机身高度。stand_command=0。"""
        base_height = self._get_base_heights()
        self.base_height = base_height
        height_error = torch.square(base_height - self.cfg.rewards.base_height_target_quad)
        reward = torch.exp(-height_error / self.cfg.rewards.base_height_sigma_quad)
        return reward * (self.stand_command.squeeze(-1) == 0).float()

    def _reward_base_height_handstand(self):
        """handstand 双足期望高度 0.5。stand_command=-1。"""
        base_height = self._get_base_heights()
        self.base_height = base_height
        height_error = torch.square(base_height - self.cfg.rewards.base_height_target_handstand)
        reward = torch.exp(-height_error / self.cfg.rewards.base_height_sigma_stand)
        rew = reward * (self.stand_command.squeeze(-1) == -1).float()
        return rew

    def _reward_base_height_legstand(self):
        """legstand 双足期望高度 0.5。stand_command=1。"""
        base_height = self._get_base_heights()
        self.base_height = base_height
        height_error = torch.square(base_height - self.cfg.rewards.base_height_target_legstand)
        reward = torch.exp(-height_error / self.cfg.rewards.base_height_sigma_stand)
        return reward * (self.stand_command.squeeze(-1) == 1).float()

    def _reward_foot_slip(self):
        """惩罚支撑腿打滑：quad 四腿，handstand 后腿，legstand 前腿。"""
        cmd = self.stand_command.squeeze(-1)
        contact_feet_vel = self.feet_vel * self.contact_filt.unsqueeze(-1)
        # Penalize feet sliding while in contact
        penalize = torch.square(contact_feet_vel[:, :, :3])
        return torch.sum(penalize, dim=(1, 2))

    def _reward_rear_contact_hand(self):
        """惩罚腾空腿触地：handstand 前腿 FL/FR，legstand 后腿 RL/RR。"""
        cmd = self.stand_command.squeeze(-1)
        front_contact = torch.sum(self.contact_filt[:, [0, 1]].float(), dim=1)
        rear_contact = torch.sum(self.contact_filt[:, [2, 3]].float(), dim=1)
        return (
            front_contact * (cmd == -1).float()
            + rear_contact * (cmd == 1).float()
        )

    def _reward_rear_feet_contact_handstand(self):
        """handstand：两只后脚同时着地才满分，直接奖励"后腿撑稳"。stand_command=-1。"""
        rear_contact = torch.sum(self.contact_filt[:, 2:4].float(), dim=1) / 2.0
        return rear_contact * (self.stand_command.squeeze(-1) == -1).float()

    def _foot_clearance_reward(self, foot_ids):
        """摆动腿抬脚高度跟踪（参考 Walk-These-Ways）：
        ‖v_xy‖ · (foot_z - terrain - target - offset)²，无 contact 门控。
        """
        terrain_h = self.measured_feet_heights.mean(dim=-1).transpose(0, 1)  # (N, 4)
        feet_h = self.feet_pos[:, foot_ids, 2] - terrain_h[:, foot_ids]
        height_error = (
            feet_h
            - self.cfg.rewards.foot_clearance_target
            - self.cfg.rewards.foot_height_offset
        )
        feet_vel_xy_norm = torch.norm(self.feet_vel[:, foot_ids, :2], dim=-1)
        clearance_error = torch.sum(
            feet_vel_xy_norm * torch.square(height_error),
            dim=-1,
        )
        return torch.exp(-clearance_error / self.cfg.rewards.foot_clearance_tracking_sigma)

    def _reward_foot_clearance_quad(self):
        """四足：四腿摆动抬脚高度。stand_command=0。"""
        return self._foot_clearance_reward([0, 1, 2, 3]) * (self.stand_command.squeeze(-1) == 0).float()

    def _reward_foot_clearance_handstand(self):
        """handstand：前腿腾空后腿摆动抬脚。stand_command=-1。"""
        return self._foot_clearance_reward([2, 3]) * (self.stand_command.squeeze(-1) == -1).float()

    def _reward_foot_clearance_legstand(self):
        """legstand：后腿腾空前腿摆动抬脚。stand_command=1。"""
        return self._foot_clearance_reward([0, 1]) * (self.stand_command.squeeze(-1) == 1).float()

    def _reward_dof_pos_handstand(self):
        """handstand：前腿腾空，惩罚前腿关节偏离目标位姿（自然下垂）。stand_command=-1。"""
        front_dof_indices = [0, 1, 2, 3, 4, 5]
        target = self.handstand_front_dof_target  # (1, 6) 前腿自然下垂目标
        reward = torch.sum(
            torch.square(self.dof_pos[:, front_dof_indices] - target),
            dim=-1,
        )
        return reward * (self.stand_command.squeeze(-1) == -1).float()

    # ---------- 后腿站立零速防漂移（新增） ----------
    def _reward_stand_still_handstand(self):
        """后腿站立 + 零速命令：窄核惩罚世界系水平线速度与偏航角速度（抹平 tracking_sigma=0.25 的平顶容忍区）。"""
        v_xy = torch.sum(torch.square(self.root_states[:, 7:9]), dim=1)
        w_z = torch.square(self.root_states[:, 12])
        err = v_xy + 0.1 * w_z
        rew = torch.exp(-err / self.cfg.rewards.stand_still_sigma)
        return rew * self._handstand_zero_cmd_mask().float()

    def _reward_com_over_feet_handstand(self):
        """后腿站立 + 零速命令：整机真实质心（含各连杆局部 com 与随机化偏移）水平投影对准两后脚中点。"""
        pos = self.rigid_state[:, :, 0:3]
        quat = self.rigid_state[:, :, 3:7]
        com_offset_w = quat_apply(
            quat.reshape(-1, 4), self.body_local_coms.reshape(-1, 3)
        ).view(self.num_envs, self.num_bodies, 3)
        com_bodies = pos + com_offset_w
        m = self.body_masses
        com_xy = torch.sum(com_bodies[:, :, :2] * m.unsqueeze(-1), dim=1) / torch.sum(m, dim=1, keepdim=True)
        feet_xy = torch.mean(self.rigid_state[:, self.rear_foot_indices, 0:2], dim=1)
        err = torch.sum(torch.square(com_xy - feet_xy), dim=1)
        rew = torch.exp(-err / self.cfg.rewards.com_over_feet_sigma)
        return rew * self._handstand_zero_cmd_mask().float()

    def _reward_lin_vel_z_world_handstand(self):
        """后腿站立：惩罚世界系竖直速度²（截断防 PhysX 偶发穿透尖峰）。"""
        vz_sq = torch.square(self.root_states[:, 9]).clamp(max=10.0)
        return vz_sq * (self.stand_command.squeeze(-1) == -1).float()

    def _reward_ang_vel_xy_world_handstand(self):
        """后腿站立：惩罚世界系水平轴角速度²（截断防 PhysX 偶发穿透尖峰）。"""
        wxy_sq = torch.sum(torch.square(self.root_states[:, 10:12]), dim=1).clamp(max=25.0)
        return wxy_sq * (self.stand_command.squeeze(-1) == -1).float()

    def _reward_dof_pos_legstand(self):
        """legstand：后腿腾空，惩罚后腿关节偏离 default。stand_command=1。"""
        rear_dof_indices = [6, 7, 8, 9, 10, 11]
        reward = torch.sum(
            torch.square(self.dof_pos[:, rear_dof_indices] - self.default_dof_pos[:, rear_dof_indices]),
            dim=-1,
        )
        return reward * (self.stand_command.squeeze(-1) == 1).float()
