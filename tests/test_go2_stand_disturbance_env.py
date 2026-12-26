#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Go2_Stand 平地强抗扰模块纯 CPU 单元测试。

不启动 IsaacGym / CUDA：
  * 在 import 之前把 ``isaacgym`` 的 GPU 绑定替换为轻量纯 Python stub；
  * 只加载 Config 与 Go2_Stand.py 的真实类定义；
  * 用 ``object.__new__`` + Mock gym 调用真实环境方法，验证抗扰状态机。

运行：
    CUDA_VISIBLE_DEVICES="" python tests/test_go2_stand_disturbance_env.py
"""

import os

# 必须在 import torch 之前彻底屏蔽 CUDA，保证纯 CPU 运行。
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import copy
import importlib
import math
import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch  # noqa: E402  (CUDA 已在上方屏蔽)

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


# ---------------------------------------------------------------------------
# 1. 纯 Python isaacgym stub（只提供 import 与真实方法所需的最小接口）
# ---------------------------------------------------------------------------
def _install_isaacgym_stubs():
    if "isaacgym" in sys.modules:
        return

    def normalize(x, eps=1e-9):
        return x / torch.clamp(torch.norm(x, dim=-1, keepdim=True), min=eps)

    def quat_mul(a, b):
        shape = a.shape
        a = a.reshape(-1, 4)
        b = b.reshape(-1, 4)
        x1, y1, z1, w1 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        x2, y2, z2, w2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        ww = (z1 + x1) * (x2 + y2)
        yy = (w1 - y1) * (w2 + z2)
        zz = (w1 + y1) * (w2 - z2)
        xx = ww + yy + zz
        qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
        w = qq - ww + (z1 - y1) * (x2 - y2)
        x = qq - xx + (x1 + w1) * (x2 + y2)
        y = qq - yy + (w1 - x1) * (y2 + z2)
        z = qq - zz + (z1 + y1) * (w2 - z2)
        return torch.stack([x, y, z, w], dim=-1).view(shape)

    def quat_conjugate(a):
        shape = a.shape
        a = a.reshape(-1, 4)
        return torch.cat((-a[:, :3], a[:, -1:]), dim=-1).view(shape)

    def quat_apply(a, b):
        shape = b.shape
        a = a.reshape(-1, 4)
        b = b.reshape(-1, 3)
        xyz = a[:, :3]
        t = xyz.cross(b, dim=-1) * 2
        return (b + a[:, 3:] * t + xyz.cross(t, dim=-1)).view(shape)

    def quat_rotate_inverse(q, v):
        shape = q.shape
        q_w = q[:, -1]
        q_vec = q[:, :3]
        a = v * (2.0 * q_w ** 2 - 1.0).unsqueeze(-1)
        b = torch.cross(q_vec, v, dim=-1) * q_w.unsqueeze(-1) * 2.0
        c = q_vec * torch.bmm(
            q_vec.view(shape[0], 1, 3), v.view(shape[0], 3, 1)
        ).squeeze(-1) * 2.0
        return a - b + c

    def get_euler_xyz(q):
        qx, qy, qz, qw = 0, 1, 2, 3
        sinr_cosp = 2.0 * (q[:, qw] * q[:, qx] + q[:, qy] * q[:, qz])
        cosr_cosp = (q[:, qw] ** 2 - q[:, qx] ** 2 - q[:, qy] ** 2 + q[:, qz] ** 2)
        roll = torch.atan2(sinr_cosp, cosr_cosp)
        sinp = 2.0 * (q[:, qw] * q[:, qy] - q[:, qz] * q[:, qx])
        pitch = torch.where(
            torch.abs(sinp) >= 1,
            torch.sign(sinp) * (math.pi / 2.0),
            torch.asin(torch.clamp(sinp, -1.0, 1.0)),
        )
        siny_cosp = 2.0 * (q[:, qw] * q[:, qz] + q[:, qx] * q[:, qy])
        cosy_cosp = (q[:, qw] ** 2 + q[:, qx] ** 2 - q[:, qy] ** 2 - q[:, qz] ** 2)
        yaw = torch.atan2(siny_cosp, cosy_cosp)
        return roll % (2 * math.pi), pitch % (2 * math.pi), yaw % (2 * math.pi)

    def to_torch(x, dtype=torch.float, device="cpu", requires_grad=False):
        return torch.tensor(x, dtype=dtype, device=device, requires_grad=requires_grad)

    def torch_rand_float(lower, upper, shape, device):
        # 严格对齐真实 IsaacGym 的 TorchScript 签名：
        #   def torch_rand_float(lower: float, upper: float,
        #                        shape: Tuple[int, int], device: str) -> Tensor
        # 单元素元组 (m,) 在真实 GPU 训练中必然抛 RuntimeError，必须在 mock 层拦截。
        assert isinstance(shape, tuple) and len(shape) == 2, (
            "torch_rand_float 的 shape 必须为 2 元组 Tuple[int, int]，"
            f"实际收到: {shape!r}")
        return (upper - lower) * torch.rand(*shape, device=device) + lower

    torch_utils = types.ModuleType("isaacgym.torch_utils")
    for fn in (normalize, quat_mul, quat_conjugate, quat_apply,
               quat_rotate_inverse, get_euler_xyz, to_torch, torch_rand_float):
        setattr(torch_utils, fn.__name__, fn)
    torch_utils.__all__ = [
        "normalize", "quat_mul", "quat_conjugate", "quat_apply",
        "quat_rotate_inverse", "get_euler_xyz", "to_torch", "torch_rand_float",
    ]

    class CoordinateSpace:
        ENV_SPACE = 0
        LOCAL_SPACE = 1

    gymapi = types.ModuleType("isaacgym.gymapi")
    gymapi.CoordinateSpace = CoordinateSpace
    # Preview 4 官方范例使用 gymapi.ENV_SPACE 直接调用
    gymapi.ENV_SPACE = CoordinateSpace.ENV_SPACE
    gymapi.SIM_PHYSX = 1

    gymtorch = types.ModuleType("isaacgym.gymtorch")
    gymtorch.unwrap_tensor = lambda t: t
    gymtorch.wrap_tensor = lambda t: t

    gymutil = types.ModuleType("isaacgym.gymutil")
    terrain_utils = types.ModuleType("isaacgym.terrain_utils")

    isaacgym = types.ModuleType("isaacgym")
    isaacgym.__path__ = []
    isaacgym.torch_utils = torch_utils
    isaacgym.gymapi = gymapi
    isaacgym.gymtorch = gymtorch
    isaacgym.gymutil = gymutil
    isaacgym.terrain_utils = terrain_utils

    sys.modules.update({
        "isaacgym": isaacgym,
        "isaacgym.torch_utils": torch_utils,
        "isaacgym.gymapi": gymapi,
        "isaacgym.gymtorch": gymtorch,
        "isaacgym.gymutil": gymutil,
        "isaacgym.terrain_utils": terrain_utils,
    })


_install_isaacgym_stubs()

import legged_gym  # noqa: E402

# 只把 legged_gym.envs 注册成命名空间包，避免执行 envs/__init__.py 里的重任务导入。
if "legged_gym.envs" not in sys.modules:
    _envs_pkg = types.ModuleType("legged_gym.envs")
    _envs_pkg.__path__ = [os.path.join(REPO_ROOT, "legged_gym", "envs")]
    _envs_pkg.__package__ = "legged_gym"
    sys.modules["legged_gym.envs"] = _envs_pkg
    setattr(legged_gym, "envs", _envs_pkg)

ConfigModule = importlib.import_module(
    "legged_gym.envs.Go2_Stand.Go2_Stand_Config")
EnvModule = importlib.import_module(
    "legged_gym.envs.Go2_Stand.Go2_Stand")
Go2_Stand_Cfg_Yu = ConfigModule.Go2_Stand_Cfg_Yu
Go2_Stand_PPO_Yu = ConfigModule.Go2_Stand_PPO_Yu
Go2_Stand_Robot = EnvModule.Go2_Stand_Robot
ENV_SPACE = EnvModule.gymapi.ENV_SPACE


# ---------------------------------------------------------------------------
# 2. 测试辅助
# ---------------------------------------------------------------------------
class RecordingGym:
    """记录 root state / 外力调用，不触碰任何仿真后端。"""

    def __init__(self):
        self.root_calls = []
        self.force_calls = []
        self.event_order = []
        self.simulate_calls = 0

    def set_actor_root_state_tensor(self, sim, tensor):
        self.root_calls.append(("all", tensor.clone()))
        self.event_order.append("root_all")

    def set_actor_root_state_tensor_indexed(self, sim, tensor, ids, n):
        self.root_calls.append(("indexed", tensor.clone(), ids.clone(), int(n)))
        self.event_order.append("root_indexed")

    def apply_rigid_body_force_tensors(self, sim, forceTensor, torqueTensor, space):
        self.force_calls.append(
            (forceTensor.clone(), torqueTensor.clone(), space))
        self.event_order.append("force")

    def simulate(self, sim):
        self.simulate_calls += 1
        self.event_order.append("simulate")

    def fetch_results(self, sim, upgrade):
        pass

    def refresh_dof_state_tensor(self, sim):
        pass

    def set_dof_actuation_force_tensor(self, sim, tensor):
        self.event_order.append("dof")


def make_domain_rand_cfg():
    """复制真实 Config 的 domain_rand 到可安全修改的 SimpleNamespace。"""
    dr = types.SimpleNamespace()
    for name in dir(Go2_Stand_Cfg_Yu.domain_rand):
        if name.startswith("__"):
            continue
        value = getattr(Go2_Stand_Cfg_Yu.domain_rand, name)
        if callable(value):
            continue
        setattr(dr, name, copy.deepcopy(value))
    return dr


def make_cfg():
    return types.SimpleNamespace(
        domain_rand=make_domain_rand_cfg(),
        commands=Go2_Stand_Cfg_Yu.commands,
        control=types.SimpleNamespace(decimation=4),
        normalization=types.SimpleNamespace(
            clip_actions=100.0, clip_observations=100.0),
    )


def make_robot(num_envs=4, num_bodies=5, base_body_index=1,
               cfg=None, dt=0.02):
    robot = object.__new__(Go2_Stand_Robot)
    robot.cfg = cfg if cfg is not None else make_cfg()
    robot.device = "cpu"
    robot.num_envs = num_envs
    robot.num_bodies = num_bodies
    robot.base_body_index = base_body_index
    robot.dt = dt
    robot.sim = object()
    robot.gym = RecordingGym()
    robot.root_states = torch.zeros(num_envs, 13, dtype=torch.float32)
    robot.stand_command = torch.zeros(num_envs, 1, dtype=torch.float32)
    robot.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
    robot.common_step_counter = 0
    robot._init_disturbance_buffers()
    return robot


class TestGo2StandDisturbance(unittest.TestCase):

    # ---------------- 1. 红线兼容校验 ----------------
    def test_config_red_lines(self):
        cfg = Go2_Stand_Cfg_Yu
        ppo = Go2_Stand_PPO_Yu

        self.assertEqual(cfg.env.num_single_obs, 54)
        self.assertEqual(cfg.env.single_num_privileged_obs, 106)
        self.assertEqual(cfg.terrain.mesh_type, "trimesh")
        self.assertEqual(len(cfg.terrain.terrain_proportions), 15)
        self.assertAlmostEqual(cfg.terrain.terrain_proportions[14], 1.0)
        self.assertEqual(cfg.terrain.rough_height_range, [0.005, 0.025])

        angles = cfg.init_state.default_joint_angles
        expected = {
            "FL_hip_joint": 0.1, "RL_hip_joint": 0.1,
            "FR_hip_joint": -0.1, "RR_hip_joint": -0.1,
            "FL_thigh_joint": 0.8, "RL_thigh_joint": 0.8,
            "FR_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
            "FL_calf_joint": -1.5, "RL_calf_joint": -1.5,
            "FR_calf_joint": -1.5, "RR_calf_joint": -1.5,
        }
        for name, value in expected.items():
            self.assertAlmostEqual(angles[name], value, places=6)

        self.assertEqual(ppo.algorithm.learning_rate, 1e-4)
        self.assertEqual(ppo.algorithm.schedule, "fixed")
        self.assertEqual(ppo.algorithm.entropy_coef, 0.001)

        self.assertEqual(cfg.domain_rand.friction_range, [0.15, 1.2])
        self.assertEqual(cfg.domain_rand.added_base_mass_range, [-1.0, 3.0])

    # ---------------- 2. 课程缩放 ----------------
    def test_curriculum_scale(self):
        robot = make_robot(num_envs=1, num_bodies=2)
        dr = robot.cfg.domain_rand

        start = dr.disturbance_curriculum_start_scale
        ramp = dr.disturbance_curriculum_ramp_steps
        expected = {
            0: start,
            ramp // 2: start + 0.5 * (1.0 - start),
            ramp: 1.0,
            ramp * 3: 1.0,
        }
        for step, value in expected.items():
            robot.common_step_counter = step
            self.assertAlmostEqual(robot._get_disturbance_scale(), value, places=6)

        dr.disturbance_curriculum = False
        robot.common_step_counter = 0
        self.assertEqual(robot._get_disturbance_scale(), 1.0)

    # ---------------- 3. 起身保护期 ----------------
    def test_grace_period_blocks_all_disturbance(self):
        robot = make_robot(num_envs=4, num_bodies=5, base_body_index=0)
        grace_steps = robot._seconds_to_steps(robot.cfg.domain_rand.push_grace_s)
        self.assertEqual(grace_steps, 100)

        robot.episode_length_buf[:] = torch.tensor([0, 50, 99, 10])
        robot.push_countdown[:] = 0
        robot.disturbance_idle_steps[:] = 0
        push_before = robot.push_countdown.clone()
        idle_before = robot.disturbance_idle_steps.clone()

        for _ in range(20):
            robot._update_push_robots()
            robot._update_persistent_disturbance()
            robot._apply_persistent_disturbance()

        self.assertEqual(len(robot.gym.root_calls), 0)
        self.assertEqual(len(robot.gym.force_calls), 0)
        self.assertTrue(torch.equal(robot.push_countdown, push_before))
        self.assertTrue(torch.equal(robot.disturbance_idle_steps, idle_before))
        self.assertTrue(torch.all(robot.disturbance_active_steps == 0))
        self.assertTrue(torch.all(robot.disturbance_forces == 0))
        self.assertTrue(torch.all(robot.disturbance_torques == 0))

    # ---------------- 4. 增量式速度冲量 ----------------
    def test_additive_push(self):
        robot = make_robot(num_envs=4, num_bodies=5, base_body_index=0)
        robot.stand_command[:, 0] = torch.tensor([1.0, 0.0, -1.0, 0.0])
        robot.common_step_counter = 36000  # scale = 1.0
        env_ids = torch.tensor([0, 1, 2], dtype=torch.long)

        # 大初始速度：若实现为 overwrite，结果会被打回 ±幅值内，无法保持 >= 1.2。
        self.assertTrue(robot.disturbance_forces.is_contiguous())
        self.assertEqual(robot.disturbance_forces.dtype, torch.float32)
        self.assertEqual(robot.disturbance_torques.shape, (4, 5, 3))

        for _ in range(20):
            robot.root_states[:, 7:9] = 2.0
            robot.root_states[:, 10:13] = 0.0
            before = robot.root_states.clone()
            robot.gym.root_calls.clear()
            robot._push_robots(env_ids)

            self.assertEqual(len(robot.gym.root_calls), 1)
            kind, tensor, ids, n = robot.gym.root_calls[0]
            self.assertEqual(kind, "indexed")
            self.assertEqual(n, 3)
            self.assertTrue(torch.equal(ids.long(), env_ids))
            self.assertTrue(torch.equal(robot.gym.root_calls[0][1], robot.root_states))

            delta = robot.root_states - before
            # 未传入的 env 完全不动
            self.assertTrue(torch.all(delta[3] == 0))
            # 加法叠加（不是覆写）
            self.assertTrue(torch.all(robot.root_states[env_ids, 7] >= 1.2 - 1e-6))
            self.assertTrue(torch.all(robot.root_states[env_ids, 8] >= 1.2 - 1e-6))

            for i in (0, 2):  # 双足
                self.assertLessEqual(abs(delta[i, 7].item()), 0.7 + 1e-6)
                self.assertLessEqual(abs(delta[i, 8].item()), 0.75 + 1e-6)
                self.assertLessEqual(
                    torch.max(torch.abs(delta[i, 10:13])).item(), 0.6 + 1e-6)
            # 四足
            self.assertLessEqual(abs(delta[1, 7].item()), 0.8 + 1e-6)
            self.assertLessEqual(abs(delta[1, 8].item()), 0.8 + 1e-6)
            self.assertLessEqual(
                torch.max(torch.abs(delta[1, 10:13])).item(), 0.6 + 1e-6)

        # overwrite 兼容模式：只调用一次，且速度落在幅值内
        robot.cfg.domain_rand.push_mode = "overwrite"
        robot.root_states[:, 7:9] = 2.0
        robot.gym.root_calls.clear()
        robot._push_robots(env_ids)
        self.assertEqual(len(robot.gym.root_calls), 1)
        self.assertTrue(torch.all(torch.abs(robot.root_states[torch.tensor([0, 2]), 7]) <= 0.7 + 1e-6))
        self.assertLessEqual(abs(robot.root_states[1, 7].item()), 0.8 + 1e-6)

    # ---------------- 5. 持续外力/力矩状态机 + 子步施力 ----------------
    def test_persistent_disturbance_state_machine_and_substeps(self):
        cfg = make_cfg()
        cfg.domain_rand.disturbance_duration_range_s = [0.30, 0.30]
        robot = make_robot(num_envs=3, num_bodies=5, base_body_index=2, cfg=cfg)
        robot.stand_command[:, 0] = torch.tensor([0.0, 1.0, -1.0])
        robot.episode_length_buf[:] = 1000
        robot.disturbance_idle_steps[:] = 0
        robot.common_step_counter = 36000  # scale = 1.0

        torch.manual_seed(123)
        robot._update_persistent_disturbance()

        # 0.30s / 0.02s = 15 步
        self.assertTrue(torch.all(robot.disturbance_active_steps == 15))
        base = robot.base_body_index
        for i in range(3):
            force = robot.disturbance_forces[i, base]
            torque = robot.disturbance_torques[i, base]
            self.assertFalse(
                torch.all(force == 0) and torch.all(torque == 0),
                msg="每个触发 env 至少施加外力或力矩之一")
            # 非 base body 恒为 0
            for body in range(robot.num_bodies):
                if body == base:
                    continue
                self.assertTrue(torch.all(robot.disturbance_forces[i, body] == 0))
                self.assertTrue(torch.all(robot.disturbance_torques[i, body] == 0))
            # 幅值不超过对应模式配置
            if i == 0:  # 四足
                self.assertLessEqual(abs(force[0].item()), 55.0 + 1e-5)
                self.assertLessEqual(abs(force[1].item()), 55.0 + 1e-5)
                self.assertLessEqual(abs(force[2].item()), 15.0 + 1e-5)
                self.assertLessEqual(abs(torque[0].item()), 15.0 + 1e-5)
                self.assertLessEqual(abs(torque[1].item()), 15.0 + 1e-5)
            else:  # 双足
                self.assertLessEqual(abs(force[0].item()), 45.0 + 1e-5)
                self.assertLessEqual(abs(force[1].item()), 45.0 + 1e-5)
                self.assertLessEqual(abs(force[2].item()), 10.0 + 1e-5)
                self.assertLessEqual(abs(torque[0].item()), 18.0 + 1e-5)
                self.assertLessEqual(abs(torque[1].item()), 20.0 + 1e-5)
            self.assertEqual(torque[2].item(), 0.0)

        # 活跃时每调用一次就施力，space 必须 ENV_SPACE
        robot.gym.force_calls.clear()
        robot._apply_persistent_disturbance()
        self.assertEqual(len(robot.gym.force_calls), 1)
        _, _, space = robot.gym.force_calls[0]
        self.assertEqual(space, ENV_SPACE)

        # 真实 step()：用刚刚触发的真实外力/力矩，decimation=4 → 4 个子步，
        # 每个 simulate 前施力一次，space 必须 ENV_SPACE。
        robot.cfg.domain_rand.delay = False
        robot.num_actions = 12
        robot.actions = torch.zeros(3, 12)
        robot.last_actions = torch.zeros(3, 12)
        robot.torques = torch.zeros(3, 12)
        robot.obs_buf = torch.zeros(3, 54)
        robot.privileged_obs_buf = None
        robot.prev_privileged_obs_buf = torch.zeros(3, 106)
        robot.obs_hist_buf = torch.zeros(3, 270)
        robot.rew_buf = torch.zeros(3)
        robot.reset_buf = torch.zeros(3, dtype=torch.long)
        robot.extras = {}
        robot.render = lambda: None
        robot.post_physics_step = lambda: None
        robot._compute_torques = lambda actions: torch.zeros(3, 12)

        robot.gym.force_calls.clear()
        robot.gym.event_order.clear()
        robot.step(torch.zeros(3, 12))
        self.assertEqual(len(robot.gym.force_calls), 4)
        self.assertEqual(robot.gym.event_order,
                         ["dof", "force", "simulate"] * 4)
        for _, _, space in robot.gym.force_calls:
            self.assertEqual(space, ENV_SPACE)
        # step 未推进状态机（post_physics_step 被 mock），仍保持 15 步
        self.assertTrue(torch.all(robot.disturbance_active_steps == 15))

        # 第 1~14 次 update 后仍活跃；第 15 次到期归零并重采样 idle
        for _ in range(14):
            robot._update_persistent_disturbance()
        self.assertTrue(torch.all(robot.disturbance_active_steps == 1))
        robot._update_persistent_disturbance()
        self.assertTrue(torch.all(robot.disturbance_active_steps == 0))
        self.assertTrue(torch.all(robot.disturbance_forces == 0))
        self.assertTrue(torch.all(robot.disturbance_torques == 0))
        self.assertTrue(torch.all(robot.disturbance_idle_steps >= 200))

        # 无活跃外力时不再调用施力接口（直接调用与 step 子步均不调用）
        robot.gym.force_calls.clear()
        robot._apply_persistent_disturbance()
        self.assertEqual(len(robot.gym.force_calls), 0)

        robot.gym.force_calls.clear()
        robot.gym.event_order.clear()
        robot.step(torch.zeros(3, 12))
        self.assertEqual(len(robot.gym.force_calls), 0)
        self.assertEqual(robot.gym.event_order,
                         ["dof", "simulate"] * 4)

    # ---------------- 6. Reset 清理 ----------------
    def test_reset_clears_only_selected_envs(self):
        robot = make_robot(num_envs=4, num_bodies=5, base_body_index=3)
        base = robot.base_body_index
        robot.disturbance_active_steps[:] = 10
        robot.disturbance_forces[:, base, :] = torch.tensor([1.5, -2.0, 0.5])
        robot.disturbance_torques[:, base, :] = torch.tensor([0.3, 0.7, 0.0])
        before_forces = robot.disturbance_forces.clone()
        before_torques = robot.disturbance_torques.clone()

        env_ids = torch.tensor([0, 2], dtype=torch.long)
        robot._reset_disturbance_idx(env_ids)

        for i in (0, 2):
            self.assertEqual(robot.disturbance_active_steps[i].item(), 0)
            self.assertTrue(torch.all(robot.disturbance_forces[i] == 0))
            self.assertTrue(torch.all(robot.disturbance_torques[i] == 0))
            self.assertGreaterEqual(robot.push_countdown[i].item(), 200)
            self.assertLessEqual(robot.push_countdown[i].item(), 400)
            self.assertGreaterEqual(robot.disturbance_idle_steps[i].item(), 200)
            self.assertLessEqual(robot.disturbance_idle_steps[i].item(), 400)

        for i in (1, 3):
            self.assertEqual(robot.disturbance_active_steps[i].item(), 10)
            self.assertTrue(torch.equal(robot.disturbance_forces[i], before_forces[i]))
            self.assertTrue(torch.equal(robot.disturbance_torques[i], before_torques[i]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
