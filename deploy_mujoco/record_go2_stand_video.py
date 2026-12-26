#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Go2 三模式站立（四足 / 后腿站立 / 前腿倒立）+ 行走 + 抗扰 MuJoCo 离线高清录屏脚本。

严格对齐 deploy_mujoco/sim2sim_go2_stand.py 的物理参数、54×6 观测与 PD 控制，
使用 MuJoCo EGL 离屏渲染 (1280x720 @ 50 FPS) 绘制 3D 速度/外力箭头与实时中文 HUD，
输出通用 H.264 MP4（若无 ffmpeg 则自动回退 GStreamer VP9）。
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import math
import shutil
import subprocess
import sys
import time
import types
import warnings
from collections import deque

import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial.transform import Rotation as R

import legged_gym
from legged_gym import LEGGED_GYM_ROOT_DIR

# 避免触发 legged_gym/envs/__init__.py 导入 isaacgym
if "legged_gym.envs" not in sys.modules:
    _envs_pkg = types.ModuleType("legged_gym.envs")
    _envs_pkg.__path__ = [os.path.join(LEGGED_GYM_ROOT_DIR, "legged_gym", "envs")]
    _envs_pkg.__package__ = "legged_gym"
    sys.modules["legged_gym.envs"] = _envs_pkg
    setattr(legged_gym, "envs", _envs_pkg)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from sim2sim_config_loader import load_cfg  # noqa: E402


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


def load_rough_mujoco_model(xml_dir, amp_m=0.025, seed=42, half_size_m=12.0):
    """动态构建全屏连续粗糙微地形（24m × 24m hfield），返回 (model, spawn_z)。"""
    amp_m = float(amp_m)
    half_size_m = float(half_size_m)
    n_cells = int(round((2.0 * half_size_m) / 0.1))
    grid_n = n_cells + 1
    coarse_n = max(4, n_cells // 2 + 1)

    rng = np.random.default_rng(int(seed))
    coarse = rng.uniform(0.0, 1.0, size=(coarse_n, coarse_n))
    zoom_factor = (grid_n - 1) / float(coarse_n - 1)
    fine = np.clip(ndimage.zoom(coarse, zoom_factor, order=1)[:grid_n, :grid_n], 0.0, 1.0)
    z_height = 2.0 * amp_m

    xml = f"""<mujoco model="go2 rough micro-terrain scene">
  <include file="go2.xml" />
  <statistic center="0 0 0.1" extent="0.8" />
  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.25 0.25 0.25" specular="0.1 0.1 0.1" />
    <rgba haze="0.15 0.25 0.35 1" />
    <global azimuth="-130" elevation="-20" offwidth="1920" offheight="1080" />
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072" />
    <texture type="2d" name="rough_tex" builtin="checker" mark="edge"
             rgb1="0.32 0.36 0.30" rgb2="0.22 0.25 0.21" markrgb="0.55 0.55 0.50"
             width="300" height="300" />
    <material name="rough_mat" texture="rough_tex" texuniform="true" texrepeat="24 24" reflectance="0.12" />
    <hfield name="rough_hf" nrow="{grid_n}" ncol="{grid_n}"
            size="{half_size_m:.2f} {half_size_m:.2f} {z_height:.4f} 0.05" />
  </asset>
  <worldbody>
    <light pos="4 4 6" dir="-0.4 -0.4 -1" directional="true" diffuse="0.8 0.8 0.78" />
    <geom name="rough_floor" type="hfield" hfield="rough_hf" pos="0 0 0"
          material="rough_mat" friction="1.0 0.005 0.0001" />
    <geom name="outer_floor" type="plane" pos="0 0 -0.05" size="0 0 0.05" material="rough_mat" />
  </worldbody>
</mujoco>
"""
    tmp_path = os.path.join(xml_dir, f"_tmp_record_rough_{os.getpid()}.xml")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(xml)
        model = mujoco.MjModel.from_xml_path(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    model.hfield_data[:] = fine.astype(np.float32).ravel()
    mid = grid_n // 2
    local_peak = float(np.max(fine[mid - 3 : mid + 4, mid - 3 : mid + 4]) * z_height)
    return model, local_peak + 0.42

Go2_Stand_Cfg_Yu = load_cfg(
    "legged_gym/envs/Go2_Stand/Go2_Stand_Config.py",
    "Go2_Stand_Cfg_Yu",
)

import torch  # noqa: E402

warnings.filterwarnings("ignore", message=".*CUDA initialization.*")
torch.set_num_threads(4)


class Sim2simCfg(Go2_Stand_Cfg_Yu):
    class sim_config:
        mujoco_model_path = f"{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/go2/scene_terrain.xml"
        sim_duration = 60.0
        dt = 0.005
        decimation = 4

    class robot_config:
        kps = np.array([28.0] * 12, dtype=np.double)
        kds = np.array([0.7] * 12, dtype=np.double)
        tau_limit = 33.5 * np.ones(12, dtype=np.double)
        default_dof_pos = np.array(
            [
                0.1, 0.8, -1.5,   # FL
                -0.1, 1.0, -1.5,  # FR
                0.1, 0.8, -1.5,   # RL
                -0.1, 1.0, -1.5,  # RR
            ],
            dtype=np.double,
        )


# ---------------------------------------------------------------------------
# 剧本编排：四足行走+抗扰 -> 后腿站立+行走+双方向抗扰 -> 前腿倒立+行走+双方向抗扰 -> 优雅回四足
# ---------------------------------------------------------------------------
# 每条 segment: (t_start, t_end, stand_cmd, (vx, vy, yaw), stage_id, stage_title, action_desc)
DEFAULT_SEGMENTS = [
    # Stage 1: 四足行走与抗扰
    (0.0,  1.5,  0.0, (0.00, 0.00, 0.00), 1, "阶段 1 · 四足行走与抗扰", "初始化站稳 (Warmup)"),
    (1.5,  4.5,  0.0, (0.80, 0.00, 0.00), 1, "阶段 1 · 四足行走与抗扰", "四足高速前进行走 (vx = 0.80 m/s)"),
    (4.5,  7.0,  0.0, (0.45, 0.25, 0.45), 1, "阶段 1 · 四足行走与抗扰", "四足斜向平移 + 转向"),
    (7.0, 10.5,  0.0, (0.35, 0.00, 0.00), 1, "阶段 1 · 四足行走与抗扰", "四足行进中承受 40N 侧向推扰"),
    (10.5, 11.5, 0.0, (0.00, 0.00, 0.00), 1, "阶段 1 · 四足行走与抗扰", "稳停归零，准备切入后腿站立"),

    # Stage 2: 后腿站立、双足行走与抗扰
    (11.5, 14.5, -1.0, (0.00, 0.00, 0.00), 2, "阶段 2 · 后腿站立行走与抗扰", "四足 -> 后腿站立平稳起立"),
    (14.5, 17.5, -1.0, (0.30, 0.00, 0.00), 2, "阶段 2 · 后腿站立行走与抗扰", "后腿双足前进行走 (vx = 0.30 m/s)"),
    (17.5, 20.0, -1.0, (0.20, 0.00, 0.40), 2, "阶段 2 · 后腿站立行走与抗扰", "后腿双足边走边转向"),
    (20.0, 26.5, -1.0, (0.00, 0.00, 0.00), 2, "阶段 2 · 后腿站立行走与抗扰", "后腿站立多方向强推抗扰 (35N)"),
    (26.5, 29.0,  0.0, (0.00, 0.00, 0.00), 2, "阶段 2 · 后腿站立行走与抗扰", "后腿站立 -> 平稳切回四足"),

    # Stage 3: 前腿倒立、倒立行走与抗扰
    (29.0, 32.5,  1.0, (0.00, 0.00, 0.00), 3, "阶段 3 · 前腿倒立行走与抗扰", "四足 -> 前腿倒立平稳起立"),
    (32.5, 35.5,  1.0, (0.28, 0.00, 0.00), 3, "阶段 3 · 前腿倒立行走与抗扰", "前腿倒立前进行走 (vx = 0.28 m/s)"),
    (35.5, 38.0,  1.0, (0.18, 0.00, -0.35), 3, "阶段 3 · 前腿倒立行走与抗扰", "前腿倒立边走边转向"),
    (38.0, 44.5,  1.0, (0.00, 0.00, 0.00), 3, "阶段 3 · 前腿倒立行走与抗扰", "前腿倒立多方向推力抗扰 (30N)"),
    (44.5, 47.0,  0.0, (0.00, 0.00, 0.00), 3, "阶段 3 · 前腿倒立行走与抗扰", "前腿倒立 -> 平稳切回四足收尾"),
]

# 每条 disturbance: (t_start, duration, force_xyz_world, label)
DEFAULT_DISTURBANCES = [
    (7.6,  0.5, (0.0,  40.0, 0.0), "+Y 侧向推力 40 N"),
    (20.6, 0.5, (0.0,  35.0, 0.0), "+Y 侧向推力 35 N"),
    (23.4, 0.5, (-35.0, 0.0, 0.0), "-X 纵向推力 35 N"),
    (38.6, 0.5, (0.0, -30.0, 0.0), "-Y 侧向推力 30 N"),
    (41.4, 0.5, (30.0,  0.0, 0.0), "+X 纵向推力 30 N"),
]


def _query_segment(t, segments):
    for seg in segments:
        if seg[0] <= t < seg[1]:
            return seg
    return segments[-1]


def _query_disturbance(t, disturbances):
    for t0, dur, fxyz, label in disturbances:
        if t0 <= t < t0 + dur:
            prog = (t - t0) / max(dur, 1e-6)
            return np.asarray(fxyz, dtype=np.double), label, dur, prog
    return None, "", 0.0, 0.0


def _attitude_from_qpos(qpos):
    quat_xyzw = qpos[3:7].astype(np.double)[[1, 2, 3, 0]]
    r = R.from_quat(quat_xyzw)
    gvec = r.apply(np.array([0.0, 0.0, -1.0]), inverse=True).astype(np.double)
    pitch_deg = math.degrees(math.atan2(float(gvec[0]), -float(gvec[2])))
    tilt_deg = math.degrees(math.asin(float(np.clip(gvec[1], -1.0, 1.0))))
    return pitch_deg, tilt_deg, gvec, r


# ---------------------------------------------------------------------------
# 3D 箭头绘制到 mujoco.Renderer.scene
# ---------------------------------------------------------------------------
def _append_arrow(scene, pos, vec, rgba, radius=0.02, scale=0.7, min_len=0.08, max_len=1.0):
    if scene.ngeom >= scene.maxgeom:
        return
    norm = float(np.linalg.norm(vec))
    length = min(norm * scale, max_len)
    if norm < 1e-6 or length < min_len:
        return
    target_quat = np.zeros(4)
    mat = np.zeros(9)
    mujoco.mju_quatZ2Vec(target_quat, vec / norm)
    mujoco.mju_quat2Mat(mat, target_quat)
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        type=mujoco.mjtGeom.mjGEOM_ARROW,
        size=[radius, radius, length],
        pos=np.asarray(pos, dtype=np.double),
        mat=mat.flatten(),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def _add_scene_arrows(scene, data, base_id, cmd_xyz, force_xyz, arrow_mode="all"):
    if arrow_mode == "none":
        return
    base_pos = data.qpos[:3].astype(np.double)
    base_quat = data.qpos[3:7].astype(np.double)

    if arrow_mode == "all":
        # 速度箭头起点：机器人上方世界系 +Z 0.34m（站立/倒立时也不被身体遮挡）
        vel_origin = base_pos + np.array([0.0, 0.0, 0.34], dtype=np.double)

        # 目标速度（机体系 -> 世界系）
        tgt_body = np.array([cmd_xyz[0], cmd_xyz[1], 0.0], dtype=np.double)
        tgt_world = np.zeros(3)
        mujoco.mju_rotVecQuat(tgt_world, tgt_body, base_quat)
        tgt_world[2] = 0.0

        # 实际水平速度（世界系）
        cur_world = np.array([data.qvel[0], data.qvel[1], 0.0], dtype=np.double)

        _append_arrow(scene, vel_origin, tgt_world, [0.15, 0.95, 0.35, 0.92], radius=0.016, scale=0.85)
        _append_arrow(scene, vel_origin + np.array([0.0, 0.0, 0.04]), cur_world, [0.20, 0.65, 1.0, 0.92], radius=0.014, scale=0.85)

    # 外力推扰大红箭头（从推力反方向指向机器人质心，直观醒目）
    if force_xyz is not None:
        f_norm = float(np.linalg.norm(force_xyz))
        if f_norm > 1e-6:
            f_dir = force_xyz / f_norm
            f_len = max(min(f_norm / 45.0 * 0.85, 1.05), 0.30)
            body_center = np.array(data.xpos[base_id][:3], dtype=np.double)
            # 箭头尾部在受力侧外部，箭头尖指向机器人质心，视觉上像“推力撞击机器狗”
            arrow_start = body_center - f_dir * (f_len + 0.14)
            _append_arrow(
                scene,
                arrow_start,
                force_xyz,
                [1.0, 0.12, 0.12, 0.98],
                radius=0.028,
                scale=f_len / f_norm,
                min_len=0.25,
                max_len=1.05,
            )


# ---------------------------------------------------------------------------
# 中英文高清 HUD 叠加 (PIL)
# ---------------------------------------------------------------------------
def _load_font(size):
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


class HudOverlay:
    MODE_META = {
        0: ("四足模式 (Quadruped)", (56, 189, 248)),
        -1: ("后腿站立 (Rear-Leg Handstand)", (52, 211, 153)),
        1: ("前腿倒立 (Front-Leg Handstand)", (251, 191, 36)),
    }

    def __init__(self, width, height, total_time, terrain_label):
        self.w = width
        self.h = height
        self.total_time = float(total_time)
        self.terrain_label = terrain_label
        self.f_title = _load_font(22)
        self.f_stage = _load_font(20)
        self.f_body = _load_font(17)
        self.f_small = _load_font(15)
        self.f_alert = _load_font(22)

    def render(
        self,
        rgb_frame,
        t,
        stand_cmd,
        stage_title,
        action_desc,
        cmd_xyz,
        vel_xy,
        pitch_deg,
        tilt_deg,
        base_z,
        disturb_label,
        disturb_dur,
        disturb_prog,
    ):
        img = Image.fromarray(rgb_frame).convert("RGBA")
        overlay = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        mode_text, mode_color = self.MODE_META.get(int(stand_cmd), ("Unknown", (200, 200, 200)))

        # 1. 左上主状态卡片
        card_x0, card_y0, card_x1, card_y1 = 22, 20, 520, 204
        draw.rounded_rectangle(
            [card_x0, card_y0, card_x1, card_y1],
            radius=14,
            fill=(15, 23, 42, 195),
            outline=(148, 163, 184, 110),
            width=2,
        )
        # 左侧模式色条
        draw.rounded_rectangle(
            [card_x0 + 6, card_y0 + 12, card_x0 + 13, card_y1 - 12],
            radius=3,
            fill=mode_color + (255,),
        )

        tx = card_x0 + 26
        draw.text((tx, card_y0 + 12), f"Unitree Go2 · {self.terrain_label}", font=self.f_title, fill=(248, 250, 252, 255))
        draw.text((tx, card_y0 + 44), f"{stage_title}", font=self.f_stage, fill=mode_color + (255,))
        draw.text((tx, card_y0 + 74), f"模式: {mode_text}", font=self.f_body, fill=(226, 232, 240, 255))
        draw.text((tx, card_y0 + 100), f"动作: {action_desc}", font=self.f_body, fill=(241, 245, 249, 255))

        tele_1 = f"指令 vx={cmd_xyz[0]:+.2f}  vy={cmd_xyz[1]:+.2f} m/s  yaw={cmd_xyz[2]:+.2f} rad/s"
        tele_2 = f"实测 |v|={vel_xy:.2f} m/s   Pitch={pitch_deg:+5.1f}°   Roll={tilt_deg:+4.1f}°   z={base_z:.2f} m"
        draw.text((tx, card_y0 + 134), tele_1, font=self.f_small, fill=(148, 163, 184, 255))
        draw.text((tx, card_y0 + 160), tele_2, font=self.f_small, fill=(203, 213, 225, 255))

        # 2. 右上角时间卡片 + 外力推扰警示卡
        time_box = [self.w - 220, 20, self.w - 22, 68]
        draw.rounded_rectangle(
            time_box,
            radius=12,
            fill=(15, 23, 42, 195),
            outline=(148, 163, 184, 110),
            width=2,
        )
        draw.text(
            (time_box[0] + 18, time_box[1] + 11),
            f"t = {t:5.2f} s / {self.total_time:.0f} s",
            font=self.f_body,
            fill=(248, 250, 252, 255),
        )

        if disturb_label:
            ax0, ay0, ax1, ay1 = self.w - 375, 82, self.w - 22, 166
            draw.rounded_rectangle(
                [ax0, ay0, ax1, ay1],
                radius=14,
                fill=(153, 27, 27, 225),
                outline=(252, 165, 165, 230),
                width=2,
            )
            draw.ellipse([ax0 + 18, ay0 + 18, ax0 + 32, ay0 + 32], fill=(254, 202, 202, 255))
            draw.text((ax0 + 42, ay0 + 10), "外部推扰施加中", font=self.f_alert, fill=(254, 242, 242, 255))
            draw.text((ax0 + 18, ay0 + 42), f"{disturb_label} × {disturb_dur:.1f} s", font=self.f_body, fill=(254, 202, 202, 255))
            # 推力进度条
            bar_x0, bar_y0, bar_x1, bar_y1 = ax0 + 18, ay1 - 14, ax1 - 18, ay1 - 7
            draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=3, fill=(69, 10, 10, 220))
            fill_x = int(bar_x0 + (bar_x1 - bar_x0) * np.clip(disturb_prog, 0.0, 1.0))
            draw.rounded_rectangle([bar_x0, bar_y0, max(bar_x0 + 4, fill_x), bar_y1], radius=3, fill=(254, 202, 202, 255))

        # 3. 底部图例 + 总进度条
        bar_h = 46
        by0 = self.h - bar_h - 14
        draw.rounded_rectangle(
            [22, by0, self.w - 22, self.h - 14],
            radius=12,
            fill=(15, 23, 42, 185),
            outline=(148, 163, 184, 90),
            width=1,
        )
        # 图例
        ly = by0 + 10
        legend_items = [
            ((38, 220, 95, 255), "绿箭头: 目标速度"),
            ((56, 165, 255, 255), "蓝箭头: 实际速度"),
            ((248, 60, 60, 255), "红箭头: 外力推扰"),
        ]
        lx = 38
        for col, label in legend_items:
            draw.ellipse([lx, ly + 4, lx + 12, ly + 16], fill=col)
            draw.text((lx + 18, ly), label, font=self.f_small, fill=(226, 232, 240, 255))
            lx += 165

        # 右侧总进度条
        px0, px1 = 560, self.w - 40
        py0, py1 = by0 + 17, by0 + 27
        draw.rounded_rectangle([px0, py0, px1, py1], radius=5, fill=(51, 65, 85, 220))
        ratio = float(np.clip(t / max(self.total_time, 1e-6), 0.0, 1.0))
        pfill = int(px0 + (px1 - px0) * ratio)
        draw.rounded_rectangle([px0, py0, max(px0 + 6, pfill), py1], radius=5, fill=mode_color + (255,))

        out = Image.alpha_composite(img, overlay).convert("RGB")
        return np.asarray(out, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 视频编码写入器（优先 imageio-ffmpeg H.264 MP4，自动回退 GStreamer）
# ---------------------------------------------------------------------------
class VideoWriter:
    def __init__(self, output_path, width, height, fps=50):
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self._mode = None
        self._writer = None
        self._proc = None

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        # 1) 优先使用 imageio-ffmpeg (H.264 yuv420p)
        try:
            import imageio
            import imageio_ffmpeg  # noqa: F401

            self._writer = imageio.get_writer(
                output_path,
                format="FFMPEG",
                mode="I",
                fps=fps,
                codec="libx264",
                pixelformat="yuv420p",
                quality=8,
                macro_block_size=16,
            )
            self._mode = "imageio_ffmpeg"
            print(f"[video] 使用 imageio-ffmpeg (H.264/yuv420p) -> {output_path}")
            return
        except Exception as exc:
            print(f"[video] imageio-ffmpeg 不可用 ({exc})，尝试 GStreamer 编码...")

        # 2) 回退 GStreamer (VP9 -> WebM，免 vp9parse/x264，画质高且主流播放器/浏览器直开)
        gst = shutil.which("gst-launch-1.0")
        if gst is None:
            raise RuntimeError("未找到 imageio-ffmpeg 或 gst-launch-1.0，无法导出视频。")

        if output_path.endswith(".mp4"):
            output_path = output_path[:-4] + ".webm"
            self.output_path = output_path
        muxer = "webmmux"
        cmd = [
            gst,
            "-q",
            "-e",
            "fdsrc",
            f"blocksize={width * height * 3}",
            "!",
            "rawvideoparse",
            "format=rgb",
            f"width={width}",
            f"height={height}",
            f"framerate={fps}/1",
            "!",
            "videoconvert",
            "!",
            "video/x-raw,format=I420",
            "!",
            "vp9enc",
            "deadline=1",
            "cpu-used=6",
            "threads=4",
            "target-bitrate=6000000",
            "!",
            muxer,
            "!",
            "filesink",
            f"location={output_path}",
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self._mode = "gstreamer"
        print(f"[video] 使用 GStreamer (VP9/{muxer}) -> {output_path}")

    def append_frame(self, frame_rgb):
        if self._mode == "imageio_ffmpeg":
            self._writer.append_data(frame_rgb)
        elif self._mode == "gstreamer":
            self._proc.stdin.write(frame_rgb.tobytes())

    def close(self):
        if self._mode == "imageio_ffmpeg" and self._writer is not None:
            self._writer.close()
        elif self._mode == "gstreamer" and self._proc is not None:
            self._proc.stdin.close()
            ret = self._proc.wait()
            if ret != 0:
                raise RuntimeError(f"GStreamer 编码失败，退出码 {ret}")


# ---------------------------------------------------------------------------
# 主仿真与录制循环
# ---------------------------------------------------------------------------
def record_video(
    model_path,
    output_path,
    width=1280,
    height=720,
    fps=50,
    rough=False,
    rough_amp=0.025,
    rough_seed=42,
    save_snapshots_dir=None,
    show_hud=False,
    arrow_mode="force",
):
    cfg = Sim2simCfg()
    dt = float(cfg.sim_config.dt)          # 0.005 s
    decimation = int(cfg.sim_config.decimation)  # 4 -> 50 Hz
    n_obs = int(cfg.env.num_single_obs)    # 54
    hist_len = int(cfg.env.num_obs_hist) + 1  # 6
    n_act = int(cfg.env.num_actions)       # 12

    if rough:
        xml_dir = os.path.dirname(os.path.abspath(cfg.sim_config.mujoco_model_path))
        model, spawn_z = load_rough_mujoco_model(xml_dir, amp_m=rough_amp, seed=rough_seed)
        terrain_label = f"粗糙微地形 (±{rough_amp * 100:.1f} cm)"
    else:
        model = mujoco.MjModel.from_xml_path(cfg.sim_config.mujoco_model_path)
        spawn_z = None
        terrain_label = "全模式站立与抗扰仿真"

    model.opt.timestep = dt
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)

    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    if rough:
        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        data.qpos[2] = spawn_z
    else:
        # 避开原点障碍物，位于开阔网格平地
        data.qpos[0] = -50.0
        data.qpos[1] = -50.0
    data.qpos[-n_act:] = cfg.robot_config.default_dof_pos
    data.qvel[:] = 0.0
    mujoco.mj_step(model, data)

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if base_id < 0:
        raise RuntimeError("找不到 base_link")

    policy = torch.jit.load(model_path, map_location="cpu")
    policy.eval()

    total_time = DEFAULT_SEGMENTS[-1][1]
    render_every = max(1, int(round(1.0 / (fps * dt))))  # 50fps @ dt=0.005 -> 每 4 步渲染 1 帧

    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.35
    cam.azimuth = 128.0
    cam.elevation = -18.0
    cam_lookat = np.array([data.qpos[0], data.qpos[1], 0.40], dtype=np.double)
    cam.lookat[:] = cam_lookat

    hud = HudOverlay(width, height, total_time, terrain_label) if show_hud else None
    writer = VideoWriter(output_path, width, height, fps=fps)

    hist_obs = deque(maxlen=hist_len)
    for _ in range(hist_len):
        hist_obs.append(np.zeros([1, n_obs], dtype=np.float32))
    policy_input = np.zeros([1, n_obs * hist_len], dtype=np.float32)

    target_q = np.zeros(n_act, dtype=np.double)
    action = np.zeros(n_act, dtype=np.double)
    target_dq = np.zeros(n_act, dtype=np.double)

    # 按阶段统计稳定性指标
    stage_stats = {}
    snapshot_times = [3.0, 7.9, 16.0, 20.9, 34.0, 38.9] if save_snapshots_dir else []
    saved_snaps = set()
    if save_snapshots_dir:
        os.makedirs(save_snapshots_dir, exist_ok=True)

    count_lowlevel = 1
    sim_step = 0
    frame_count = 0
    t_wall0 = time.time()

    try:
        while data.time < total_time - 0.5 * dt:
            t = float(data.time)
            seg = _query_segment(t, DEFAULT_SEGMENTS)
            _, _, stand_cmd, cmd_xyz, stage_id, stage_title, action_desc = seg
            x_vel_cmd, y_vel_cmd, yaw_vel_cmd = cmd_xyz
            if stand_cmd != 0.0:
                y_vel_cmd = 0.0

            force_xyz, disturb_label, disturb_dur, disturb_prog = _query_disturbance(t, DEFAULT_DISTURBANCES)

            # 1) 观测 & 50Hz 推理
            q = data.qpos[7:19].astype(np.double)
            dq = data.qvel[6:].astype(np.double)
            pitch_deg, tilt_deg, gvec, _ = _attitude_from_qpos(data.qpos)
            omega = data.qvel[3:6].astype(np.double)

            if count_lowlevel % decimation == 0:
                obs = np.zeros([1, n_obs], dtype=np.float32)
                obs[0, 0:3] = omega * cfg.normalization.obs_scales.ang_vel
                obs[0, 3:6] = gvec
                obs[0, 6] = x_vel_cmd * cfg.normalization.obs_scales.lin_vel
                obs[0, 7] = y_vel_cmd * cfg.normalization.obs_scales.lin_vel
                obs[0, 8] = yaw_vel_cmd * cfg.normalization.obs_scales.ang_vel
                obs[0, 9:21] = (q - cfg.robot_config.default_dof_pos) * cfg.normalization.obs_scales.dof_pos
                obs[0, 21:33] = dq * cfg.normalization.obs_scales.dof_vel
                obs[0, 33:45] = action
                obs[0, 45:53] = _leg_clock_input(count_lowlevel, cfg)
                obs[0, 53] = stand_cmd

                obs = np.clip(obs, -cfg.normalization.clip_observations, cfg.normalization.clip_observations)
                hist_obs.append(obs)
                for i, frame_obs in enumerate(hist_obs):
                    policy_input[0, i * n_obs : (i + 1) * n_obs] = frame_obs[0, :]

                with torch.no_grad():
                    action[:] = policy(torch.from_numpy(policy_input))[0].numpy()
                action = np.clip(action, -cfg.normalization.clip_actions, cfg.normalization.clip_actions)
                target_q = action * cfg.control.action_scale

            # 2) PD 控制
            if sim_step < 300:
                tau = pd_control(np.zeros(n_act), q, cfg.robot_config.kps, target_dq, dq, cfg.robot_config.kds, cfg)
            else:
                tau = pd_control(target_q, q, cfg.robot_config.kps, target_dq, dq, cfg.robot_config.kds, cfg)
            tau = np.clip(tau, -cfg.robot_config.tau_limit, cfg.robot_config.tau_limit)
            data.ctrl[:] = tau

            # 3) 外力推扰（mj_step 之前写入）
            if force_xyz is not None:
                data.xfrc_applied[base_id, 0:3] = force_xyz
            else:
                data.xfrc_applied[base_id, 0:3] = 0.0

            mujoco.mj_step(model, data)

            # 4) 记录阶段指标
            base_z = float(data.qpos[2])
            st = stage_stats.setdefault(
                stage_title,
                {"min_z": 999.0, "max_z": -999.0, "max_abs_tilt": 0.0, "min_pitch": 999.0, "max_pitch": -999.0},
            )
            st["min_z"] = min(st["min_z"], base_z)
            st["max_z"] = max(st["max_z"], base_z)
            st["max_abs_tilt"] = max(st["max_abs_tilt"], abs(tilt_deg))
            st["min_pitch"] = min(st["min_pitch"], pitch_deg)
            st["max_pitch"] = max(st["max_pitch"], pitch_deg)

            # 5) 渲染视频帧
            if sim_step % render_every == 0:
                # 丝滑跟随相机：跟踪 (x, y) 并微调高度适配四足/双足
                target_z = 0.48 if stand_cmd != 0.0 else 0.36
                desired_lookat = np.array([data.qpos[0], data.qpos[1], target_z], dtype=np.double)
                cam_lookat = 0.90 * cam_lookat + 0.10 * desired_lookat
                cam.lookat[:] = cam_lookat
                # 缓慢微幅绕行镜头，画面更有立体感
                cam.azimuth = 128.0 + 18.0 * math.sin(2.0 * math.pi * t / total_time)

                renderer.update_scene(data, camera=cam)
                _add_scene_arrows(
                    renderer.scene,
                    data,
                    base_id,
                    (x_vel_cmd, y_vel_cmd, yaw_vel_cmd),
                    force_xyz,
                    arrow_mode=arrow_mode,
                )
                rgb = renderer.render()

                if hud is not None:
                    vel_xy = float(np.linalg.norm(data.qvel[0:2]))
                    frame = hud.render(
                        rgb_frame=rgb,
                        t=t,
                        stand_cmd=stand_cmd,
                        stage_title=stage_title,
                        action_desc=action_desc,
                        cmd_xyz=(x_vel_cmd, y_vel_cmd, yaw_vel_cmd),
                        vel_xy=vel_xy,
                        pitch_deg=pitch_deg,
                        tilt_deg=tilt_deg,
                        base_z=base_z,
                        disturb_label=disturb_label,
                        disturb_dur=disturb_dur,
                        disturb_prog=disturb_prog,
                    )
                else:
                    frame = rgb
                writer.append_frame(frame)
                frame_count += 1

                for st_t in snapshot_times:
                    if st_t not in saved_snaps and abs(t - st_t) <= 0.025:
                        snap_path = os.path.join(save_snapshots_dir, f"snap_{st_t:05.2f}s.png")
                        Image.fromarray(frame).save(snap_path)
                        saved_snaps.add(st_t)

                if frame_count % 250 == 0:
                    elapsed = time.time() - t_wall0
                    print(f"[progress] t={t:5.2f}s / {total_time:.1f}s | frames={frame_count} | wall={elapsed:.1f}s")

            count_lowlevel += 1
            sim_step += 1
    finally:
        renderer.close()
        writer.close()

    actual_path = writer.output_path
    wall_total = time.time() - t_wall0
    size_mb = os.path.getsize(actual_path) / (1024 * 1024) if os.path.exists(actual_path) else 0.0
    print("\n================ 录制完成统计 ================")
    print(f"输出视频: {actual_path} ({size_mb:.2f} MB, {frame_count} frames @ {fps} FPS, 耗时 {wall_total:.1f}s)")
    for title, st in stage_stats.items():
        print(
            f"  - {title}: z=[{st['min_z']:.2f}, {st['max_z']:.2f}] m | "
            f"pitch=[{st['min_pitch']:+.1f}°, {st['max_pitch']:+.1f}°] | "
            f"max|roll|={st['max_abs_tilt']:.1f}°"
        )
    print("==============================================")


def main():
    parser = argparse.ArgumentParser(description="录制 Go2 三模式站立/倒立行走与抗扰高清 MuJoCo 视频")
    parser.add_argument(
        "--load_model",
        type=str,
        default=f"{LEGGED_GYM_ROOT_DIR}/logs/go2_stand/exported/policies/policy_dwaq.pt",
        help="TorchScript 策略路径",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=f"{LEGGED_GYM_ROOT_DIR}/videos/go2_stand_demo.mp4",
        help="输出视频路径 (.mp4)",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--rough", action="store_true", help="使用全屏 24m×24m 粗糙微地形录制")
    parser.add_argument("--rough-amp", type=float, default=0.025)
    parser.add_argument("--rough-seed", type=int, default=42)
    parser.add_argument("--save-snapshots-dir", type=str, default=None, help="可选：保存关键时刻截图用于核验")
    parser.add_argument("--hud", action="store_true", help="叠加中文状态文字与进度条 HUD（默认关闭，输出纯净画面）")
    parser.add_argument(
        "--arrows",
        choices=["all", "force", "none"],
        default="force",
        help="3D 箭头模式：force=仅推扰红箭头（默认），all=速度+推扰，none=无任何箭头",
    )
    args = parser.parse_args()

    record_video(
        model_path=args.load_model,
        output_path=args.output,
        width=args.width,
        height=args.height,
        fps=args.fps,
        rough=args.rough,
        rough_amp=args.rough_amp,
        rough_seed=args.rough_seed,
        save_snapshots_dir=args.save_snapshots_dir,
        show_hud=args.hud,
        arrow_mode=args.arrows,
    )


if __name__ == "__main__":
    main()
