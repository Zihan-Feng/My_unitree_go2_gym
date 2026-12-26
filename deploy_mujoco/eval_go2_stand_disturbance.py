#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Go2 三模式站立策略 —— 纯 CPU MuJoCo 离线 256 组抗扰定量压测脚本。

严格复用 deploy_mujoco/sim2sim_go2_stand.py 的：
  * 54 维单帧观测 + hist_len=6（5 历史 + 当前 = 324 维 policy_input）
  * _leg_clock_input 分腿相位
  * PD 控制 (target + default - q) * kp + (0 - dq) * kd，tau 限幅 33.5
  * dt=0.005 / decimation=4 / 前 300 物理步零动作站稳

四组测试：A 瞬时速度冲量、B 持续外力、C 持续力矩、D 负载/摩擦参数失配。
全程 CPU（禁用 CUDA），无 viewer、无 IsaacGym。
"""

import os

# 必须在 import torch 之前彻底屏蔽 CUDA，保证纯 CPU 运行。
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import json
import math
import sys
import time as _time
import types
from collections import deque

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

import legged_gym
from legged_gym import LEGGED_GYM_ROOT_DIR

# 只把 legged_gym.envs 注册成命名空间包：允许直接加载 Config 文件，但不执行
# legged_gym/envs/__init__.py（该文件会导入 isaacgym 任务，本脚本严禁触碰）。
if "legged_gym.envs" not in sys.modules:
    _envs_pkg = types.ModuleType("legged_gym.envs")
    _envs_pkg.__path__ = [os.path.join(LEGGED_GYM_ROOT_DIR, "legged_gym", "envs")]
    _envs_pkg.__package__ = "legged_gym"
    sys.modules["legged_gym.envs"] = _envs_pkg
    setattr(legged_gym, "envs", _envs_pkg)

from sim2sim_config_loader import load_cfg

Go2_Stand_Cfg_Yu = load_cfg(
    "legged_gym/envs/Go2_Stand/Go2_Stand_Config.py",
    "Go2_Stand_Cfg_Yu",
)

import torch  # noqa: E402  (config 加载后再导入，保持与参考脚本一致的顺序)
import warnings  # noqa: E402

# 纯 CPU 环境下 torch 可能探测 CUDA 并打印无害告警；这里静默掉，不影响 CPU 推理。
warnings.filterwarnings("ignore", message=".*CUDA initialization.*")

torch.set_num_threads(4)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


class Sim2simCfg(Go2_Stand_Cfg_Yu):
    """与 sim2sim_go2_stand.py 的 Sim2simCfg 完全一致。"""

    class sim_config:
        mujoco_model_path = f"{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/go2/scene_terrain.xml"
        sim_duration = 120.0
        dt = 0.005
        decimation = 4

    class robot_config:
        kps = np.array([28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28], dtype=np.double)
        kds = np.array([0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7], dtype=np.double)
        tau_limit = 33.5 * np.ones(12, dtype=np.double)
        # MuJoCo 顺序 FL, FR, RL, RR；与训练 default_joint_angles 对齐
        default_dof_pos = np.array(
            [
                0.1, 0.8, -1.5,   # FL
                -0.1, 1.0, -1.5,  # FR
                0.1, 0.8, -1.5,   # RL
                -0.1, 1.0, -1.5,  # RR
            ],
            dtype=np.double,
        )


CFG = Sim2simCfg()
DT = float(CFG.sim_config.dt)                 # 0.005
DECIMATION = int(CFG.sim_config.decimation)   # 4
N_OBS = int(CFG.env.num_single_obs)            # 54
HIST_LEN = int(CFG.env.num_obs_hist) + 1      # 6
POLICY_DIM = N_OBS * HIST_LEN                 # 324
N_ACT = int(CFG.env.num_actions)              # 12
DEFAULT_DOF_POS = CFG.robot_config.default_dof_pos
KPS = CFG.robot_config.kps
KDS = CFG.robot_config.kds
TAU_LIMIT = CFG.robot_config.tau_limit
CLIP_OBS = float(CFG.normalization.clip_observations)
CLIP_ACT = float(CFG.normalization.clip_actions)
ACTION_SCALE = float(CFG.control.action_scale)

WARMUP_STEPS = 300          # 1.5 s 零动作 PD 站稳
T_DISTURB = 5.0             # 扰动开始时刻
OBSERVE_AFTER = 4.0         # 扰动结束后继续观察 4.0 s
BASE_XY = (-50.0, -50.0)    # 远离 scene_terrain.xml 原点附近的障碍物
EPS_T = 1e-6

assert N_OBS == 54, f"go2_stand obs 应为 54 维，当前 num_single_obs={N_OBS}"
assert HIST_LEN == 6
assert POLICY_DIM == 324

MODE_SPECS = {
    "handstand": dict(
        stand_command=-1.0, vx_cmd=0.0, target_pitch=-90.0,
        zero_speed=True, z_survive=0.22, z_final=0.38,
        # held_stance（真抗扰保持）阈值：全程不得跌出倒立姿态模式
        held_min_base_z=0.36, held_max_pitch_err_deg=35.0, held_max_abs_tilt_deg=35.0,
    ),
    "handstand_walk": dict(
        stand_command=-1.0, vx_cmd=0.3, target_pitch=-90.0,
        zero_speed=False, z_survive=0.22, z_final=0.38,
        held_min_base_z=0.36, held_max_pitch_err_deg=35.0, held_max_abs_tilt_deg=35.0,
    ),
    "quad": dict(
        stand_command=0.0, vx_cmd=0.0, target_pitch=0.0,
        zero_speed=True, z_survive=0.18, z_final=None,
        held_min_base_z=0.18, held_max_pitch_err_deg=40.0, held_max_abs_tilt_deg=40.0,
    ),
    "legstand": dict(
        stand_command=1.0, vx_cmd=0.0, target_pitch=84.0,
        zero_speed=True, z_survive=0.22, z_final=0.35,
        held_min_base_z=0.34, held_max_pitch_err_deg=35.0, held_max_abs_tilt_deg=35.0,
    ),
}
MODE_ORDER = ["handstand", "handstand_walk", "quad", "legstand"]
AXES = ["+X", "-X", "+Y", "-Y"]
AXIS_VEC = {
    "+X": np.array([1.0, 0.0], dtype=np.double),
    "-X": np.array([-1.0, 0.0], dtype=np.double),
    "+Y": np.array([0.0, 1.0], dtype=np.double),
    "-Y": np.array([0.0, -1.0], dtype=np.double),
}
TORQUE_AXES = ["+Mx", "-Mx", "+My", "-My"]
TORQUE_VEC = {
    "+Mx": np.array([1.0, 0.0, 0.0]),
    "-Mx": np.array([-1.0, 0.0, 0.0]),
    "+My": np.array([0.0, 1.0, 0.0]),
    "-My": np.array([0.0, -1.0, 0.0]),
}
DV_LEVELS = [0.2, 0.4, 0.6, 0.8, 1.0]
FORCE_LEVELS = [10, 20, 30, 40, 50, 60]
FORCE_DURATIONS = [0.3, 0.5]
TORQUE_LEVELS = [5, 10, 15, 20]
TORQUE_DURATION = 0.3
PAYLOAD_LEVELS = [0.0, 1.0, 2.0, 3.0]
FRICTION_LEVELS = [0.2, 0.3, 0.5, 1.0]


# ---------------------------------------------------------------------------
# 与 sim2sim_go2_stand.py 完全一致的观测 / 控制组件
# ---------------------------------------------------------------------------
def _leg_clock_input(count_lowlevel, cfg):
    """与训练 _update_gait / clock_input 一致：分腿 sin×4 + cos×4。"""
    period = float(cfg.rewards.cycle_time)
    phase = (count_lowlevel * cfg.sim_config.dt) % period / period
    offsets = np.asarray(
        getattr(cfg.rewards, "gait_offsets", [0.0, 0.5, 0.5, 0.0]),
        dtype=np.float32,
    )
    leg_phase = (phase + offsets) % 1.0
    return np.concatenate(
        [np.sin(2.0 * np.pi * leg_phase), np.cos(2.0 * np.pi * leg_phase)],
        axis=0,
    ).astype(np.float32)


def pd_control(target_q, q, kp, target_dq, dq, kd, cfg):
    return (target_q + cfg.robot_config.default_dof_pos - q) * kp + (target_dq - dq) * kd


def _attitude_from_qpos(qpos):
    """无奇异姿态角：机体系重力投影 gvec。"""
    quat = qpos[3:7].astype(np.double)[[1, 2, 3, 0]]  # wxyz -> xyzw
    r = R.from_quat(quat)
    gvec = r.apply(np.array([0.0, 0.0, -1.0]), inverse=True).astype(np.double)
    pitch_deg = math.degrees(math.atan2(float(gvec[0]), -float(gvec[2])))
    tilt_deg = math.degrees(math.asin(float(np.clip(gvec[1], -1.0, 1.0))))
    return pitch_deg, tilt_deg, gvec


def _snapshot(data):
    pitch, tilt, _ = _attitude_from_qpos(data.qpos)
    return dict(
        t=float(data.time),
        z=float(data.qpos[2]),
        pitch=pitch,
        tilt=tilt,
        vxy=float(np.linalg.norm(data.qvel[0:2])),
        x=float(data.qpos[0]),
        y=float(data.qpos[1]),
    )


def _append_snapshot(series, snap):
    for k in series:
        series[k].append(snap[k])


def load_model(cfg):
    model = mujoco.MjModel.from_xml_path(cfg.sim_config.mujoco_model_path)
    model.opt.timestep = float(cfg.sim_config.dt)
    return model


def _body_geom_ids(model):
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if base_id < 0 or floor_id < 0:
        raise RuntimeError(f"找不到 base_link/floor: base_id={base_id}, floor_id={floor_id}")
    return base_id, floor_id


# ---------------------------------------------------------------------------
# 单次 rollout
# ---------------------------------------------------------------------------
def run_rollout(policy, cfg, model, spec, total_time,
                impulse_xy=None, force_xyz=None, force_duration=0.0,
                torque_xyz=None):
    """执行一次完整 rollout，返回逐物理步时间序列。

    前 300 步零动作 PD；t=5.0 施加扰动；所有扰动均在 mj_step 之前写入。
    """
    base_id, _ = _body_geom_ids(model)
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    data.qpos[-N_ACT:] = cfg.robot_config.default_dof_pos
    data.qpos[0] = BASE_XY[0]
    data.qpos[1] = BASE_XY[1]
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_step(model, data)  # 与参考脚本一致：进入循环前先走一步

    hist_obs = deque(maxlen=HIST_LEN)
    for _ in range(HIST_LEN):
        hist_obs.append(np.zeros([1, N_OBS], dtype=np.float32))
    policy_input = np.zeros([1, POLICY_DIM], dtype=np.float32)

    target_q = np.zeros(N_ACT, dtype=np.double)
    action = np.zeros(N_ACT, dtype=np.double)
    target_dq = np.zeros(N_ACT, dtype=np.double)
    zero_target = np.zeros(N_ACT, dtype=np.double)

    count_lowlevel = 1
    sim_step = 0
    pre_snap = None
    impulse_done = False
    nan_occurred = False

    series = {k: [] for k in ("t", "z", "pitch", "tilt", "vxy", "x", "y")}

    while data.time < total_time - 0.5 * DT:
        t = float(data.time)

        # t=5.0 扰动前快照（作为 post 窗口的第一个样本）
        if pre_snap is None and t >= T_DISTURB - EPS_T:
            pre_snap = _snapshot(data)
            _append_snapshot(series, pre_snap)

        # ---- 扰动（在 mj_step 之前） ----
        if impulse_xy is not None and not impulse_done and t >= T_DISTURB - EPS_T:
            data.qvel[0] += float(impulse_xy[0])
            data.qvel[1] += float(impulse_xy[1])
            impulse_done = True

        if force_xyz is not None:
            if t >= T_DISTURB - EPS_T and t < T_DISTURB + force_duration - EPS_T:
                data.xfrc_applied[base_id, 0:3] = force_xyz
            elif t >= T_DISTURB + force_duration - EPS_T:
                data.xfrc_applied[base_id, 0:3] = 0.0

        if torque_xyz is not None:
            if t >= T_DISTURB - EPS_T and t < T_DISTURB + force_duration - EPS_T:
                data.xfrc_applied[base_id, 3:6] = torque_xyz
            elif t >= T_DISTURB + force_duration - EPS_T:
                data.xfrc_applied[base_id, 3:6] = 0.0

        # ---- 与参考脚本一致的 54 维观测 ----
        q = data.qpos[7:19].astype(np.double)
        dq = data.qvel[6:].astype(np.double)
        quat = data.qpos[3:7].astype(np.double)[[1, 2, 3, 0]]
        r = R.from_quat(quat)
        v = r.apply(data.qvel[:3], inverse=True).astype(np.double)
        omega = data.qvel[3:6].astype(np.double)
        gvec = r.apply(np.array([0.0, 0.0, -1.0]), inverse=True).astype(np.double)

        if count_lowlevel % DECIMATION == 0:
            obs = np.zeros([1, N_OBS], dtype=np.float32)
            obs[0, 0:3] = omega * cfg.normalization.obs_scales.ang_vel
            obs[0, 3:6] = gvec
            obs[0, 6] = spec["vx_cmd"] * cfg.normalization.obs_scales.lin_vel
            obs[0, 7] = 0.0
            obs[0, 8] = 0.0
            obs[0, 9:21] = (q - cfg.robot_config.default_dof_pos) * cfg.normalization.obs_scales.dof_pos
            obs[0, 21:33] = dq * cfg.normalization.obs_scales.dof_vel
            obs[0, 33:45] = action
            obs[0, 45:53] = _leg_clock_input(count_lowlevel, cfg)
            obs[0, 53] = spec["stand_command"]

            obs = np.clip(obs, -CLIP_OBS, CLIP_OBS)
            hist_obs.append(obs)
            for i, frame in enumerate(hist_obs):
                policy_input[0, i * N_OBS:(i + 1) * N_OBS] = frame[0, :]

            with torch.no_grad():
                action[:] = policy(torch.from_numpy(policy_input))[0].detach().numpy()
            action = np.clip(action, -CLIP_ACT, CLIP_ACT)
            target_q = action * cfg.control.action_scale

        # ---- 前 300 物理步零动作 PD 站稳，之后策略 PD ----
        if sim_step < WARMUP_STEPS:
            tau = pd_control(zero_target, q, KPS, target_dq, dq, KDS, cfg)
        else:
            tau = pd_control(target_q, q, KPS, target_dq, dq, KDS, cfg)
        tau = np.clip(tau, -TAU_LIMIT, TAU_LIMIT)
        data.ctrl[:] = tau

        mujoco.mj_step(model, data)

        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            nan_occurred = True
            break

        _append_snapshot(series, _snapshot(data))
        count_lowlevel += 1
        sim_step += 1

    return series, pre_snap, nan_occurred


# ---------------------------------------------------------------------------
# 指标计算
# ---------------------------------------------------------------------------
def _abs_angle_diff_deg(angle, target):
    """最短圆弧角差绝对值，严格落在 [0, 180]°，避免 atan2 在 ±180° 处跳变。"""
    a = np.asarray(angle, dtype=np.float64)
    return np.abs(((a - float(target) + 180.0) % 360.0) - 180.0)


def _finite_round(value, ndigits=4):
    if value is None:
        return None
    v = float(value)
    if not math.isfinite(v):
        return None
    return round(v, ndigits)


def compute_metrics(series, pre_snap, nan_occurred, spec, t_end, total_time):
    t = np.asarray(series["t"], dtype=np.float64)
    z = np.asarray(series["z"], dtype=np.float64)
    pitch = np.asarray(series["pitch"], dtype=np.float64)
    tilt = np.asarray(series["tilt"], dtype=np.float64)
    vxy = np.asarray(series["vxy"], dtype=np.float64)
    x = np.asarray(series["x"], dtype=np.float64)
    y = np.asarray(series["y"], dtype=np.float64)

    if t.size == 0:
        return dict(
            survived=False, held_stance=False,
            min_base_z=None, final_base_z=None,
            final_pitch_deg=None, max_pitch_err_deg=None,
            max_abs_tilt_deg=None, recovery_time_s=None,
            post_drift_xy_m=None,
        )

    post = t >= T_DISTURB - EPS_T
    if not np.any(post):
        post = np.ones_like(t, dtype=bool)
    last = t >= total_time - 1.0 - EPS_T
    if not np.any(last):
        last = np.zeros_like(t, dtype=bool)
        last[-1] = True

    z_post = z[post]
    pitch_post = pitch[post]
    tilt_post = tilt[post]
    min_z = float(np.min(z_post))

    mean_z_last = float(np.mean(z[last]))
    mean_pitch_last = float(np.mean(pitch[last]))
    mean_tilt_last = float(np.mean(tilt[last]))

    target_pitch = float(spec["target_pitch"])
    if spec["z_final"] is None:  # quad
        final_ok = abs(mean_pitch_last) <= 30.0 and abs(mean_tilt_last) <= 30.0
    else:
        if spec["stand_command"] < 0:
            final_ok = mean_pitch_last <= -60.0
        else:
            final_ok = mean_pitch_last >= 55.0
        final_ok = final_ok and mean_z_last >= float(spec["z_final"])

    finite_ok = (not nan_occurred) and bool(
        np.isfinite(z_post).all() and np.isfinite(pitch_post).all()
        and np.isfinite(tilt_post).all()
    )
    survived = bool(finite_ok and min_z > float(spec["z_survive"]) and final_ok)

    # 缺陷 1：真抗扰保持（held_stance）——除 survived 外，扰动开始至观察结束全程
    # 不得跌出当前姿态模式（高度 / 俯仰误差 / 横滚倾角三项同时满足）。
    pitch_err_post = _abs_angle_diff_deg(pitch_post, target_pitch)
    max_pitch_err = float(np.max(pitch_err_post))
    max_abs_tilt = float(np.max(np.abs(tilt_post)))
    held_stance = bool(
        survived
        and min_z >= float(spec["held_min_base_z"])
        and max_pitch_err <= float(spec["held_max_pitch_err_deg"])
        and max_abs_tilt <= float(spec["held_max_abs_tilt_deg"])
    )

    # 恢复时间：t_end 之后首次连续 0.3 s 满足姿态（零速模式再加 |v_xy|）
    # 缺陷 3：角度误差统一走最短圆弧差，保证在 [0, 180]° 内无跳变。
    cond = (_abs_angle_diff_deg(pitch, target_pitch) <= 10.0) & (np.abs(tilt) <= 8.0)
    if spec["zero_speed"]:
        cond = cond & (vxy <= 0.12)
    n_intervals = int(round(0.3 / DT))  # 60 个 0.005 s 区间
    recovery = None
    for i in range(t.size):
        if t[i] < t_end - EPS_T:
            continue
        j = i + n_intervals
        if j >= t.size:
            break
        if t[j] - t[i] < 0.3 - EPS_T:
            continue
        if bool(np.all(cond[i:j + 1])):
            recovery = max(0.0, float(t[i] - t_end))
            break

    drift = None
    if pre_snap is not None and t.size > 0:
        drift = float(math.hypot(float(x[-1]) - pre_snap["x"],
                                 float(y[-1]) - pre_snap["y"]))

    return dict(
        survived=survived,
        held_stance=held_stance,
        min_base_z=_finite_round(min_z),
        final_base_z=_finite_round(float(z[-1])),
        final_pitch_deg=_finite_round(float(pitch[-1]), 3),
        max_pitch_err_deg=_finite_round(max_pitch_err, 3),
        max_abs_tilt_deg=_finite_round(max_abs_tilt, 3),
        recovery_time_s=_finite_round(recovery, 3),
        post_drift_xy_m=_finite_round(drift),
        # 辅助诊断字段（不影响判定）
        final_window_mean_base_z=_finite_round(mean_z_last),
        final_window_mean_pitch_deg=_finite_round(mean_pitch_last, 3),
        final_window_mean_abs_tilt_deg=_finite_round(abs(mean_tilt_last), 3),
    )


# ---------------------------------------------------------------------------
# 四组 Suite
# ---------------------------------------------------------------------------
def make_case(suite, mode, spec, total_time, t_end, metrics):
    case = dict(
        suite=suite,
        mode=mode,
        stand_command=float(spec["stand_command"]),
        vx_cmd=float(spec["vx_cmd"]),
        target_pitch_deg=float(spec["target_pitch"]),
        zero_speed_mode=bool(spec["zero_speed"]),
        observe_start_s=T_DISTURB,
        observe_end_s=float(total_time),
        disturbance_end_s=float(t_end),
    )
    case.update(metrics)
    return case


def run_suite_a(policy, model, modes, progress):
    results = []
    total = len(modes) * len(AXES) * len(DV_LEVELS)
    idx = 0
    for mode in modes:
        spec = MODE_SPECS[mode]
        for axis in AXES:
            for dv in DV_LEVELS:
                idx += 1
                unit = AXIS_VEC[axis]
                series, pre, nan = run_rollout(
                    policy, CFG, model, spec, total_time=T_DISTURB + OBSERVE_AFTER,
                    impulse_xy=dv * unit,
                )
                metrics = compute_metrics(series, pre, nan, spec,
                                          t_end=T_DISTURB,
                                          total_time=T_DISTURB + OBSERVE_AFTER)
                case = make_case("A", mode, spec, T_DISTURB + OBSERVE_AFTER,
                                 T_DISTURB, metrics)
                case.update(dict(axis=axis, dv_mps=float(dv)))
                results.append(case)
                if idx % 10 == 0 or idx == total:
                    progress(f"Suite A {idx}/{total}")
    return results


def run_suite_b(policy, model, modes, progress):
    results = []
    total = len(modes) * len(AXES) * len(FORCE_LEVELS) * len(FORCE_DURATIONS)
    idx = 0
    for mode in modes:
        spec = MODE_SPECS[mode]
        for axis in AXES:
            unit = AXIS_VEC[axis]
            for force_n in FORCE_LEVELS:
                for duration in FORCE_DURATIONS:
                    idx += 1
                    total_time = T_DISTURB + duration + OBSERVE_AFTER
                    force = np.array([force_n * unit[0], force_n * unit[1], 0.0])
                    series, pre, nan = run_rollout(
                        policy, CFG, model, spec, total_time=total_time,
                        force_xyz=force, force_duration=duration,
                    )
                    metrics = compute_metrics(series, pre, nan, spec,
                                              t_end=T_DISTURB + duration,
                                              total_time=total_time)
                    case = make_case("B", mode, spec, total_time,
                                     T_DISTURB + duration, metrics)
                    case.update(dict(axis=axis, force_n=float(force_n),
                                     duration_s=float(duration)))
                    results.append(case)
                    if idx % 12 == 0 or idx == total:
                        progress(f"Suite B {idx}/{total}")
    return results


def run_suite_c(policy, model, modes, progress):
    results = []
    total = len(TORQUE_AXES) * len(TORQUE_LEVELS)
    idx = 0
    spec = MODE_SPECS["handstand"]
    for axis in TORQUE_AXES:
        unit = TORQUE_VEC[axis]
        for torque_nm in TORQUE_LEVELS:
            idx += 1
            total_time = T_DISTURB + TORQUE_DURATION + OBSERVE_AFTER
            torque = torque_nm * unit
            series, pre, nan = run_rollout(
                policy, CFG, model, spec, total_time=total_time,
                torque_xyz=torque, force_duration=TORQUE_DURATION,
            )
            metrics = compute_metrics(series, pre, nan, spec,
                                      t_end=T_DISTURB + TORQUE_DURATION,
                                      total_time=total_time)
            case = make_case("C", "handstand", spec, total_time,
                             T_DISTURB + TORQUE_DURATION, metrics)
            case.update(dict(axis=axis, torque_nm=float(torque_nm),
                             duration_s=TORQUE_DURATION))
            results.append(case)
            if idx % 4 == 0 or idx == total:
                progress(f"Suite C {idx}/{total}")
    return results


def run_suite_d(policy, model_path, progress):
    results = []
    total = len(PAYLOAD_LEVELS) * len(FRICTION_LEVELS)
    idx = 0
    spec = MODE_SPECS["handstand"]
    total_time = 15.0
    for mass_delta in PAYLOAD_LEVELS:
        for friction in FRICTION_LEVELS:
            idx += 1
            model = load_model(CFG)
            base_id, _ = _body_geom_ids(model)
            model.body_mass[base_id] += float(mass_delta)
            # 缺陷 2：MuJoCo 接触滑动摩擦取两侧 geom 的 max；脚底 geom 自带 0.6，
            # 只改 floor 会被覆盖（且脚底已 priority=1，抬 floor priority 仍会并列）。
            # 因此把全部 geom（含 floor 与脚底）的滑动摩擦统一设为目标 μ，确保真实生效。
            model.geom_friction[:, 0] = float(friction)
            series, pre, nan = run_rollout(
                policy, CFG, model, spec, total_time=total_time,
            )
            metrics = compute_metrics(series, pre, nan, spec,
                                      t_end=T_DISTURB, total_time=total_time)
            case = make_case("D", "handstand", spec, total_time,
                             T_DISTURB, metrics)
            case.update(dict(mass_delta_kg=float(mass_delta),
                             friction=float(friction),
                             baseline=bool(mass_delta == 0.0 and friction == 1.0)))
            results.append(case)
            if idx % 4 == 0 or idx == total:
                progress(f"Suite D {idx}/{total}")
    return results


# ---------------------------------------------------------------------------
# 控制台 Markdown 输出
# ---------------------------------------------------------------------------
def _yn(ok):
    return "✅" if ok else "❌"


def _fmt_rec(v):
    return "—" if v is None else f"{v:.2f}"


def _fmt_z(v):
    return "—" if v is None else f"{v:.3f}"


def print_detail_table(cases, columns):
    header = "| " + " | ".join(columns.keys()) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    print(header)
    print(sep)
    for c in cases:
        row = []
        for key, fmt in columns.values():
            val = c.get(key)
            row.append(fmt(val))
        print("| " + " | ".join(row) + " |")


def print_suite_a(cases):
    print("\n### Suite A — 瞬时速度冲量推扰（Impulse Push，t=5.0s 起观察 4.0s）\n")
    cols = {
        "mode": ("mode", lambda v: str(v)),
        "dir": ("axis", lambda v: str(v)),
        "dv(m/s)": ("dv_mps", lambda v: f"{v:.1f}"),
        "held": ("held_stance", _yn),
        "survived": ("survived", _yn),
        "min_z": ("min_base_z", _fmt_z),
        "final_z": ("final_base_z", _fmt_z),
        "final_pitch": ("final_pitch_deg", lambda v: "—" if v is None else f"{v:.1f}"),
        "max_pitch_err": ("max_pitch_err_deg", lambda v: "—" if v is None else f"{v:.1f}"),
        "max_tilt": ("max_abs_tilt_deg", lambda v: "—" if v is None else f"{v:.1f}"),
        "rec(s)": ("recovery_time_s", _fmt_rec),
        "drift(m)": ("post_drift_xy_m", _fmt_z),
    }
    print_detail_table(cases, cols)


def print_suite_b(cases, duration):
    print(f"\n### Suite B — 持续外力推搡（时长 {duration:.1f}s，结束后观察 4.0s）\n")
    sub = [c for c in cases if abs(c["duration_s"] - duration) < 1e-9]
    cols = {
        "mode": ("mode", lambda v: str(v)),
        "dir": ("axis", lambda v: str(v)),
        "F(N)": ("force_n", lambda v: f"{v:.0f}"),
        "held": ("held_stance", _yn),
        "survived": ("survived", _yn),
        "min_z": ("min_base_z", _fmt_z),
        "final_z": ("final_base_z", _fmt_z),
        "final_pitch": ("final_pitch_deg", lambda v: "—" if v is None else f"{v:.1f}"),
        "max_pitch_err": ("max_pitch_err_deg", lambda v: "—" if v is None else f"{v:.1f}"),
        "max_tilt": ("max_abs_tilt_deg", lambda v: "—" if v is None else f"{v:.1f}"),
        "rec(s)": ("recovery_time_s", _fmt_rec),
        "drift(m)": ("post_drift_xy_m", _fmt_z),
    }
    print_detail_table(sub, cols)


def print_suite_c(cases):
    print("\n### Suite C — 持续外力矩扰动（0.3s，结束后观察 4.0s）\n")
    cols = {
        "mode": ("mode", lambda v: str(v)),
        "axis": ("axis", lambda v: str(v)),
        "M(N·m)": ("torque_nm", lambda v: f"{v:.0f}"),
        "held": ("held_stance", _yn),
        "survived": ("survived", _yn),
        "min_z": ("min_base_z", _fmt_z),
        "final_z": ("final_base_z", _fmt_z),
        "final_pitch": ("final_pitch_deg", lambda v: "—" if v is None else f"{v:.1f}"),
        "max_pitch_err": ("max_pitch_err_deg", lambda v: "—" if v is None else f"{v:.1f}"),
        "max_tilt": ("max_abs_tilt_deg", lambda v: "—" if v is None else f"{v:.1f}"),
        "rec(s)": ("recovery_time_s", _fmt_rec),
        "drift(m)": ("post_drift_xy_m", _fmt_z),
    }
    print_detail_table(cases, cols)


def print_suite_d(cases):
    print("\n### Suite D — 负载 / 摩擦参数失配（handstand 零速，t=5.0→15.0s 稳态 10s）\n")
    cols = {
        "mass+kg": ("mass_delta_kg", lambda v: f"{v:+.1f}"),
        "friction": ("friction", lambda v: f"{v:.1f}"),
        "held": ("held_stance", _yn),
        "survived": ("survived", _yn),
        "min_z": ("min_base_z", _fmt_z),
        "final_z": ("final_base_z", _fmt_z),
        "final_pitch": ("final_pitch_deg", lambda v: "—" if v is None else f"{v:.1f}"),
        "max_pitch_err": ("max_pitch_err_deg", lambda v: "—" if v is None else f"{v:.1f}"),
        "max_tilt": ("max_abs_tilt_deg", lambda v: "—" if v is None else f"{v:.1f}"),
        "rec(s)": ("recovery_time_s", _fmt_rec),
        "drift(m)": ("post_drift_xy_m", _fmt_z),
    }
    print_detail_table(cases, cols)


def _max_flag(cases, value_key, flag_key):
    """在给定子集中，返回指定布尔标志为 True 的最大 value（无则 None）。"""
    vals = [c[value_key] for c in cases if c.get(flag_key)]
    if not vals:
        return None
    return max(vals)


def _fmt_limit(held, surv, unit="", spec="{:.0f}"):
    """主显示 held_stance 极限；若 survived 更高，括号附注自恢复极限。"""
    if held is None and surv is None:
        return "—"
    if held is None:
        return f"— (自恢复{spec.format(surv)}{unit})"
    if surv is not None and float(surv) > float(held) + 1e-9:
        return f"{spec.format(held)}{unit} (自恢复{spec.format(surv)}{unit})"
    return f"{spec.format(held)}{unit}"


def print_summary(suite_a, suite_b, suite_c, suite_d, modes):
    print("\n## 各模式各方向最大可抗极限汇总（主指标 held_stance / 括号内 survived）\n")
    print("说明：held_stance=真·抗扰保持不倒（全程未跌出姿态模式）；"
          "survived=未翻车且末段恢复目标姿态（含摔倒后自行起身）。\n")
    print("A=瞬时速度冲量最大可抗 dv；B=持续外力最大可抗 F（0.3s / 0.5s）；"
          "— 表示该模式/方向未测或全部失败。\n")
    header = "| Mode | +X | -X | +Y | -Y |"
    print(header)
    print("|---|---|---|---|---|")
    for mode in modes:
        cells = []
        for axis in AXES:
            parts = []
            if suite_a:
                sub_a = [c for c in suite_a if c["mode"] == mode and c["axis"] == axis]
                va_h = _max_flag(sub_a, "dv_mps", "held_stance")
                va_s = _max_flag(sub_a, "dv_mps", "survived")
                parts.append("A: " + _fmt_limit(va_h, va_s, " m/s", "{:.1f}"))
            if suite_b:
                sub_b = [c for c in suite_b if c["mode"] == mode and c["axis"] == axis]
                b30 = [c for c in sub_b if abs(c["duration_s"] - 0.3) < 1e-9]
                b50 = [c for c in sub_b if abs(c["duration_s"] - 0.5) < 1e-9]
                b30_h = _max_flag(b30, "force_n", "held_stance")
                b30_s = _max_flag(b30, "force_n", "survived")
                b50_h = _max_flag(b50, "force_n", "held_stance")
                b50_s = _max_flag(b50, "force_n", "survived")
                if b30_h is None and b30_s is None and b50_h is None and b50_s is None:
                    parts.append("B: —")
                else:
                    s30 = _fmt_limit(b30_h, b30_s, "N", "{:.0f}")
                    s50 = _fmt_limit(b50_h, b50_s, "N", "{:.0f}")
                    parts.append(f"B: {s30}/0.3s, {s50}/0.5s")
            cells.append("<br>".join(parts))
        print(f"| {mode} | " + " | ".join(cells) + " |")
    print("\n注：A/B 数值为已测梯度内的最大通过值；若最高档仍通过，表示真实极限不低于该值。")

    if suite_c:
        print("\n**Suite C（handstand 持续力矩 0.3s）最大可抗力矩（held_stance，括号内 survived）：**\n")
        print("| Mode | +Mx | -Mx | +My | -My |")
        print("|---|---|---|---|---|")
        cells = []
        for t_axis in TORQUE_AXES:
            sub_c = [c for c in suite_c if c["axis"] == t_axis]
            vc_h = _max_flag(sub_c, "torque_nm", "held_stance")
            vc_s = _max_flag(sub_c, "torque_nm", "survived")
            cells.append(_fmt_limit(vc_h, vc_s, " N·m", "{:.0f}"))
        print("| handstand | " + " | ".join(cells) + " |")

    if suite_d:
        print("\n**Suite D（handstand 10s 零速稳态）参数边界（held_stance，括号内 survived）：**\n")
        base = [c for c in suite_d if c["baseline"]]
        if base:
            b = base[0]
            print(f"- 基线（+0kg, μ=1.0）：held={_yn(b['held_stance'])}, "
                  f"survived={_yn(b['survived'])}")
        max_mass_h = _max_flag(
            [c for c in suite_d if abs(c["friction"] - 1.0) < 1e-9],
            "mass_delta_kg", "held_stance")
        max_mass_s = _max_flag(
            [c for c in suite_d if abs(c["friction"] - 1.0) < 1e-9],
            "mass_delta_kg", "survived")
        mass_txt = _fmt_limit(max_mass_h, max_mass_s, " kg", "{:+.1f}")
        if max_mass_h is not None and max_mass_h >= max(PAYLOAD_LEVELS):
            mass_txt += "（held 最高档仍通过）"
        print(f"- μ=1.0 时最大附加质量：{mass_txt}")
        ok_fric_h = [c["friction"] for c in suite_d
                     if abs(c["mass_delta_kg"]) < 1e-9 and c["held_stance"]]
        ok_fric_s = [c["friction"] for c in suite_d
                     if abs(c["mass_delta_kg"]) < 1e-9 and c["survived"]]
        min_fric_h = min(ok_fric_h) if ok_fric_h else None
        min_fric_s = min(ok_fric_s) if ok_fric_s else None
        fric_txt = _fmt_limit(min_fric_h, min_fric_s, "", "{:.1f}")
        if min_fric_h is not None and min_fric_h <= min(FRICTION_LEVELS):
            fric_txt += "（held 最低档仍通过）"
        print(f"- +0kg 时最小可保持滑动摩擦系数：{fric_txt}")
        held_n = sum(1 for c in suite_d if c["held_stance"])
        surv_n = sum(1 for c in suite_d if c["survived"])
        print(f"- 16 组质量×摩擦组合通过数：held {held_n}/{len(suite_d)}，"
              f"survived {surv_n}/{len(suite_d)}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Go2 三模式站立策略纯 CPU MuJoCo 抗扰压测")
    parser.add_argument(
        "--model", type=str,
        default=f"{LEGGED_GYM_ROOT_DIR}/logs/go2_stand/exported/policies/policy_dwaq.pt",
        help="策略 JIT 路径",
    )
    parser.add_argument(
        "--output-json", type=str,
        default=f"{LEGGED_GYM_ROOT_DIR}/logs/go2_stand/eval_disturbance_baseline.json",
        help="结果 JSON 输出路径",
    )
    parser.add_argument(
        "--modes", type=str, default="handstand,handstand_walk,quad,legstand",
        help="逗号分隔的模式列表",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = [m for m in modes if m not in MODE_SPECS]
    if unknown or not modes:
        raise SystemExit(f"未知模式: {unknown}; 可选 {MODE_ORDER}")
    # 去重并保持标准顺序
    modes = [m for m in MODE_ORDER if m in set(modes)]

    t_start = _time.time()
    print("=" * 100)
    print("Go2 三模式站立策略 · 纯 CPU MuJoCo 256 组抗扰定量压测")
    print(f"model      : {args.model}")
    print(f"output     : {args.output_json}")
    print(f"modes      : {', '.join(modes)}")
    print(f"physics    : dt={DT}, decimation={DECIMATION} (policy {1.0/(DT*DECIMATION):.0f} Hz, "
          f"PD {1.0/DT:.0f} Hz)")
    print(f"control    : kp=28.0, kd=0.7, tau_limit=33.5, action_scale={ACTION_SCALE}")
    print(f"warmup     : {WARMUP_STEPS} steps ({WARMUP_STEPS*DT:.1f}s) zero-action PD; "
          f"disturbance at t={T_DISTURB:.1f}s")
    print(f"robot xy   : {BASE_XY} (infinite floor, away from obstacles)")
    print("=" * 100)

    if not os.path.isfile(args.model):
        raise SystemExit(f"策略文件不存在: {args.model}")
    policy = torch.jit.load(args.model, map_location="cpu")
    policy.eval()

    # 只加载一次基础模型；Suite D 每个 case 重新加载并修改质量/摩擦。
    base_model = load_model(CFG)
    _body_geom_ids(base_model)

    def progress(msg):
        print(f"  [progress] {msg}", flush=True)

    suite_a = []
    if any(m in modes for m in MODE_ORDER):
        suite_a = run_suite_a(policy, base_model, [m for m in MODE_ORDER if m in modes], progress)
        print_suite_a(suite_a)

    suite_b = []
    b_modes = [m for m in ("handstand", "quad", "legstand") if m in modes]
    if b_modes:
        suite_b = run_suite_b(policy, base_model, b_modes, progress)
        for duration in FORCE_DURATIONS:
            print_suite_b(suite_b, duration)

    suite_c = []
    if "handstand" in modes:
        suite_c = run_suite_c(policy, base_model, ["handstand"], progress)
        print_suite_c(suite_c)

    suite_d = []
    if "handstand" in modes:
        suite_d = run_suite_d(policy, args.model, progress)
        print_suite_d(suite_d)

    print_summary(suite_a, suite_b, suite_c, suite_d, modes)

    elapsed = _time.time() - t_start
    output = dict(
        meta=dict(
            model=os.path.abspath(args.model),
            modes=modes,
            sim="mujoco-cpu",
            scene=CFG.sim_config.mujoco_model_path,
            robot_xy=list(BASE_XY),
            dt=DT,
            decimation=DECIMATION,
            policy_hz=1.0 / (DT * DECIMATION),
            pd_hz=1.0 / DT,
            kp=28.0,
            kd=0.7,
            tau_limit=33.5,
            action_scale=ACTION_SCALE,
            default_dof_pos=[float(v) for v in DEFAULT_DOF_POS],
            obs_dim=N_OBS,
            hist_len=HIST_LEN,
            policy_input_dim=POLICY_DIM,
            warmup_steps=WARMUP_STEPS,
            disturbance_time_s=T_DISTURB,
            observe_after_s=OBSERVE_AFTER,
            survival_base_z={"handstand": 0.22, "handstand_walk": 0.22,
                             "quad": 0.18, "legstand": 0.22},
            final_pitch_rule={"handstand": "<= -60", "handstand_walk": "<= -60",
                              "legstand": ">= +55", "quad": "|pitch| <= 30 and |tilt| <= 30"},
            target_pitch_deg={k: v["target_pitch"] for k, v in MODE_SPECS.items()},
            held_stance_thresholds={
                k: {
                    "min_base_z": v["held_min_base_z"],
                    "max_pitch_err_deg": v["held_max_pitch_err_deg"],
                    "max_abs_tilt_deg": v["held_max_abs_tilt_deg"],
                }
                for k, v in MODE_SPECS.items()
            },
            held_stance_rule=(
                "survived and min_base_z >= mode threshold and max_pitch_err_deg <= mode threshold "
                "and max_abs_tilt_deg <= mode threshold, over [disturbance_start, observe_end]"
            ),
            recovery_rule=(
                "shortest-arc |pitch-target|<=10 and |tilt|<=8 (+|vxy|<=0.12 for zero-speed modes), "
                "0.3s continuous; pitch error wrapped into [0,180]"
            ),
            friction_combination_note=(
                "Suite D 将 model.geom_friction[:,0]（全部 geom，含 floor 与脚底）统一设为目标 μ；"
                "MuJoCo 接触滑动摩擦取两侧 geom 的 max，若只改 floor 会被脚底默认 0.6 覆盖，"
                "因此必须对所有 geom 同步赋值，确保 μ=0.2/0.3/0.5/1.0 真实生效。"
            ),
            elapsed_s=round(elapsed, 2),
            device="cpu",
        ),
        suite_a=suite_a,
        suite_b=suite_b,
        suite_c=suite_c,
        suite_d=suite_d,
    )

    out_path = os.path.abspath(args.output_json)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"\n[done] {len(suite_a)+len(suite_b)+len(suite_c)+len(suite_d)} cases, "
          f"elapsed {elapsed:.1f}s")
    print(f"[done] JSON -> {out_path}")


if __name__ == "__main__":
    main()
