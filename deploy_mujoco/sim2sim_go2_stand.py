from sim2sim_config_loader import load_cfg
Go2_Stand_Cfg_Yu = load_cfg(
    "legged_gym/envs/Go2_Stand/Go2_Stand_Config.py",
    "Go2_Stand_Cfg_Yu",
)
import os
import numpy as np
import mujoco, mujoco.viewer
from collections import deque
from scipy import ndimage
from scipy.spatial.transform import Rotation as R
from legged_gym import LEGGED_GYM_ROOT_DIR
import torch
import time
import threading
from viewer_utils import VelocityArrowViewer
from pynput import keyboard

MODE_NAMES = {-1: "handstand", 0: "quad", 1: "legstand"}


class BaseHeightPlotter:
    """实时滚动绘制基座高度，并标出当前模式的期望高度。"""

    def __init__(self, cfg, dt=0.005, window_s=10.0, refresh_every=10):
        import matplotlib
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt

        self.plt = plt
        self.refresh_every = refresh_every
        self.max_points = max(2, int(window_s / (dt * refresh_every)))
        self.t_buf = deque(maxlen=self.max_points)
        self.h_buf = deque(maxlen=self.max_points)
        self._count = 0
        self.target_by_mode = {
            -1: float(cfg.rewards.base_height_target_handstand),
            0: float(cfg.rewards.base_height_target_quad),
            1: float(cfg.rewards.base_height_target_legstand),
        }
        self._stand_command = 0.0

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(8, 4.0))
        try:
            self.fig.canvas.manager.set_window_title("Base Height (real-time)")
        except Exception:
            pass
        self.h_line, = self.ax.plot([], [], color="tab:blue", linewidth=1.4, label="base z")
        self.target_line = self.ax.axhline(
            self.target_by_mode[0], color="tab:orange", linestyle="--", linewidth=1.2, label="target"
        )
        self.ax.set_xlabel("time [s]")
        self.ax.set_ylabel("base height [m]")
        self.ax.set_title("Base height (rolling window)")
        self.ax.set_ylim(0.0, 0.8)
        self.ax.grid(True, alpha=0.4)
        self.ax.legend(loc="upper right")
        self.fig.tight_layout()
        plt.show(block=False)
        plt.pause(0.001)

    def set_mode(self, stand_command):
        self._stand_command = float(stand_command)
        target = self.target_by_mode[int(self._stand_command)]
        self.target_line.set_ydata([target, target])
        self.target_line.set_label(f"target {MODE_NAMES[int(self._stand_command)]} ({target:.2f}m)")
        self.ax.legend(loc="upper right")

    def update(self, t, base_z, stand_command=None):
        if stand_command is not None and float(stand_command) != self._stand_command:
            self.set_mode(stand_command)
        self.t_buf.append(float(t))
        self.h_buf.append(float(base_z))
        self._count += 1
        if self._count % self.refresh_every != 0:
            return
        ts = np.asarray(self.t_buf)
        hs = np.asarray(self.h_buf)
        self.h_line.set_data(ts, hs)
        self.ax.relim()
        self.ax.autoscale_view(scalex=True, scaley=False)
        self.plt.pause(0.001)

    def close(self):
        self.plt.close(self.fig)


def _range_max(lo_hi):
    return float(max(abs(lo_hi[0]), abs(lo_hi[1])))


def cmd_limits_for_mode(cfg, stand_command):
    """按 stand_command 返回 (vx_max, vy_max, yaw_max)。"""
    ranges = cfg.commands.ranges_quad if stand_command == 0 else cfg.commands.ranges_hand
    return (
        _range_max(ranges.lin_vel_x),
        _range_max(ranges.lin_vel_y),
        _range_max(ranges.ang_vel_yaw),
    )


class StandModeController:
    """切换三种步态。
    手柄：A=四足(0) / B=后腿站立(-1) / Y=前腿倒立(+1)；十字键 上/左/右 同样可用。
    键盘：1=四足(0) / 2=前腿倒立(+1) / 3=后腿站立(-1)。
    """

    # Xbox / 常见手柄：A=0, B=1, X=2, Y=3
    BTN_A, BTN_B, BTN_Y = 0, 1, 3
    BTN_TO_MODE = {BTN_A: 0.0, BTN_B: -1.0, BTN_Y: 1.0}
    KEY_TO_MODE = {
        "1": 0.0,   # 四足 (quad)
        "2": 1.0,   # 前腿倒立 (legstand)
        "3": -1.0,  # 后腿站立 (handstand)
    }
    # hat: (x, y)，y=+1 上，x=-1 左，x=+1 右
    HAT_TO_MODE = {
        (0, 1): 0.0,    # 上 → quad
        (-1, 0): -1.0,  # 左 → handstand
        (1, 0): 1.0,    # 右 → legstand
    }

    def __init__(self, initial=0.0, joystick=None):
        self.stand_command = float(initial)
        self.changed = True
        self.joystick = joystick
        self._prev_btn = {self.BTN_A: False, self.BTN_B: False, self.BTN_Y: False}
        self._prev_hat = (0, 0)
        self._listener = keyboard.Listener(on_press=self._on_key)
        self._listener.daemon = True
        self._listener.start()
        print("[stand] 模式: 键盘 1=四足 / 2=前腿倒立(legstand) / 3=后腿站立(handstand)（手柄 A/B/Y 或十字键亦可）")
        print(f"[stand] 当前模式: {MODE_NAMES[int(self.stand_command)]} ({int(self.stand_command)})")

    def set_joystick(self, joystick):
        self.joystick = joystick

    def _set_mode(self, mode):
        mode = float(mode)
        if mode != self.stand_command:
            self.stand_command = mode
            self.changed = True
            print(
                f"\n[stand] 模式 -> {MODE_NAMES[int(self.stand_command)]} "
                f"({int(self.stand_command)})"
            )

    def _on_key(self, key):
        try:
            ch = key.char
        except AttributeError:
            return
        if ch in self.KEY_TO_MODE:
            self._set_mode(self.KEY_TO_MODE[ch])

    def update(self):
        """每帧轮询 A/B/Y 与十字键（边沿触发）。需在 pygame.event.pump 之后调用。"""
        if self.joystick is None:
            return
        try:
            nbtn = self.joystick.get_numbuttons()
            for btn, mode in self.BTN_TO_MODE.items():
                pressed = nbtn > btn and bool(self.joystick.get_button(btn))
                if pressed and not self._prev_btn[btn]:
                    self._set_mode(mode)
                self._prev_btn[btn] = pressed
            if self.joystick.get_numhats() >= 1:
                hat = tuple(self.joystick.get_hat(0))
                if hat != self._prev_hat and hat in self.HAT_TO_MODE:
                    self._set_mode(self.HAT_TO_MODE[hat])
                self._prev_hat = hat
        except Exception:
            return

    def consume_changed(self):
        flag = self.changed
        self.changed = False
        return flag


def quaternion_to_euler_array(quat):
    x, y, z, w = quat
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = np.arctan2(t0, t1)
    t2 = +2.0 * (w * y - z * x)
    t2 = np.clip(t2, -1.0, 1.0)
    pitch_y = np.arcsin(t2)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = np.arctan2(t3, t4)
    return np.array([roll_x, pitch_y, yaw_z])


def get_obs(data, model):
    q = data.qpos[7:19].astype(np.double)
    dq = data.qvel[6:].astype(np.double)
    quat = data.qpos[3:7].astype(np.double)[[1, 2, 3, 0]]
    r = R.from_quat(quat)
    v = r.apply(data.qvel[:3], inverse=True).astype(np.double)
    omega = data.qvel[3:6].astype(np.double)
    gvec = r.apply(np.array([0., 0., -1.]), inverse=True).astype(np.double)
    base_pos = data.qpos[0:3].astype(np.double)
    foot_positions = []
    foot_forces = 0.0
    for i in range(model.nbody):
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if body_name is not None and "foot" in body_name:
            foot_positions.append(data.xpos[i][2].copy().astype(np.double))
            foot_forces = data.cfrc_ext[i][2].copy().astype(np.double)
    return (q, dq, quat, v, omega, gvec, base_pos, foot_positions, foot_forces)


def pd_control(target_q, q, kp, target_dq, dq, kd, cfg):
    return (target_q + cfg.robot_config.default_dof_pos - q) * kp + (target_dq - dq) * kd


def apply_mode_cmd_limits(vel_arrow, cfg, stand_command):
    """按模式更新速度上限，并裁剪当前命令。"""
    limits = cmd_limits_for_mode(cfg, stand_command)
    vel_arrow.max_cmd = limits
    if stand_command == 0:
        vel_arrow.gears = [0.5, 1.0]
    else:
        # 双足最大 0.4，档位覆盖 ranges_hand
        vel_arrow.gears = [0.2, 0.4]
        vel_arrow.gear_idx = min(vel_arrow.gear_idx, len(vel_arrow.gears) - 1)
    vel_arrow._clip_cmd()
    if stand_command != 0:
        vel_arrow.cmd[1] = 0.0  # 双足不采侧向速度
    print(f"[stand] 速度上限 vx/vy/yaw = {limits}")
    print("[stand] 档位表:")
    for i, g in enumerate(vel_arrow.gears):
        mark = " <-" if i == vel_arrow.gear_idx else ""
        print(f"  [{i + 1}] {vel_arrow._format_gear_limits(g)}{mark}")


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


class DisturbanceController:
    """键盘定量推扰控制器（线程安全）。

    按键：i/I=+X  k/K=-X  j/J=+Y  l/L=-Y（世界系持续外力）
          [=降档  ]=升档  ;=切换持续时长  u/U=随机水平速度冲量  x/X=清零
    所有输入在 pynput 回调线程写入、由仿真主循环在 mj_step 前读取，
    共享状态统一由 self._lock 保护。
    """

    FORCE_GEARS = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]   # N
    DV_GEARS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.0]            # m/s，按同一档位映射
    DURATIONS = [0.3, 0.5]                                # s
    DEFAULT_FORCE_GEAR_IDX = 2                            # 30 N
    DEFAULT_DURATION_IDX = 1                              # 0.5 s
    KEY_TO_DIR = {
        "i": ((1.0, 0.0, 0.0), "+X"), "I": ((1.0, 0.0, 0.0), "+X"),
        "k": ((-1.0, 0.0, 0.0), "-X"), "K": ((-1.0, 0.0, 0.0), "-X"),
        "j": ((0.0, 1.0, 0.0), "+Y"), "J": ((0.0, 1.0, 0.0), "+Y"),
        "l": ((0.0, -1.0, 0.0), "-Y"), "L": ((0.0, -1.0, 0.0), "-Y"),
    }

    def __init__(self, enable_keyboard=True, base_body_name="base_link", dt=0.005):
        self.enable_keyboard = bool(enable_keyboard)
        self.base_body_name = str(base_body_name)
        self.dt = float(dt)
        if self.dt <= 0.0:
            raise ValueError(f"dt 必须为正数，当前 dt={dt}")

        self._lock = threading.Lock()
        self._base_id = -1
        self._rng = np.random.default_rng()

        self.force_gear_idx = self.DEFAULT_FORCE_GEAR_IDX
        self.duration_idx = self.DEFAULT_DURATION_IDX
        self._force_dir = np.zeros(3, dtype=np.double)
        self._remaining_steps = 0          # 按物理步数递减，避免 time.time() 暂停漂移
        self._force_active = False         # 当前帧是否仍有外力在施加（供画箭头）
        self._pending_impulse = None       # (dv, np.array([dx, dy]))

        self._listener = None
        if self.enable_keyboard:
            try:
                self._listener = keyboard.Listener(on_press=self._on_key)
                self._listener.daemon = True
                self._listener.start()
            except Exception as exc:  # 无键盘设备/无 DISPLAY 时不应影响仿真
                print(f"[推扰] 键盘监听启动失败，推扰功能不可用: {exc}")
                self._listener = None
        self._print_help()

    # ---------- 状态属性 ----------
    @property
    def force_gear(self):
        return float(self.FORCE_GEARS[self.force_gear_idx])

    @property
    def dv(self):
        return float(self.DV_GEARS[self.force_gear_idx])

    @property
    def duration(self):
        return float(self.DURATIONS[self.duration_idx])

    @property
    def force_active(self):
        with self._lock:
            return bool(self._force_active)

    def _duration_steps(self):
        return max(1, int(round(self.duration / self.dt)))

    def _print_help(self):
        print("[推扰] 键盘定量推扰: i/k=±X, j/l=±Y, [ ]=力档位, ;=时长, u=随机冲量, x=清零")
        print(
            f"[推扰] 默认 {self.force_gear:.0f}N × {self.duration:.1f}s，"
            f"冲量档位表 {self.DV_GEARS} m/s"
        )

    # ---------- 键盘输入 ----------
    def _on_key(self, key):
        try:
            ch = key.char
        except AttributeError:
            return
        if ch:
            self.handle_key(ch)

    def handle_key(self, ch):
        """按字符分发按键（便于无 GUI 单元测试直接调用）。"""
        if ch in self.KEY_TO_DIR:
            direction, name = self.KEY_TO_DIR[ch]
            self.trigger_force(direction, name)
        elif ch == "[":
            self.change_force_gear(-1)
        elif ch == "]":
            self.change_force_gear(+1)
        elif ch == ";":
            self.toggle_duration()
        elif ch in ("u", "U"):
            self.trigger_random_impulse()
        elif ch in ("x", "X"):
            self.clear_force()

    # ---------- 触发接口 ----------
    def trigger_force(self, direction, name="自定义"):
        """施加世界系持续外力（方向会归一化，幅值取当前档位）。"""
        direction = np.asarray(direction, dtype=np.double)
        norm = float(np.linalg.norm(direction))
        if norm <= 0.0:
            return
        with self._lock:
            self._force_dir = direction / norm
            self._remaining_steps = self._duration_steps()
            self._force_active = True
            msg = (
                f"[推扰] {name} 持续外力 {self.force_gear:.0f}N "
                f"× {self.duration:.1f}s"
            )
        print(msg)

    def change_force_gear(self, delta):
        with self._lock:
            new_idx = min(max(self.force_gear_idx + int(delta), 0), len(self.FORCE_GEARS) - 1)
            if new_idx == self.force_gear_idx:
                msg = f"[推扰] 外力档位已达边界 {self.force_gear:.0f}N"
            else:
                self.force_gear_idx = new_idx
                state = "（当前外力已同步）" if self._force_active else ""
                msg = (
                    f"[推扰] 外力档位 -> {self.force_gear:.0f}N "
                    f"持续 {self.duration:.1f}s{state}"
                )
        print(msg)

    def toggle_duration(self):
        with self._lock:
            self.duration_idx = (self.duration_idx + 1) % len(self.DURATIONS)
            msg = f"[推扰] 持续时长 -> {self.duration:.1f}s"
        print(msg)

    def trigger_random_impulse(self):
        with self._lock:
            angle = float(self._rng.uniform(0.0, 2.0 * np.pi))
            direction = np.array([np.cos(angle), np.sin(angle)], dtype=np.double)
            direction /= max(float(np.linalg.norm(direction)), 1e-12)
            dv = self.dv
            self._pending_impulse = (dv, direction)
        print(f"[推扰] 随机速度冲量 dv={dv:.2f} m/s")

    def clear_force(self):
        with self._lock:
            had_effect = (
                self._force_active
                or self._remaining_steps > 0
                or self._pending_impulse is not None
            )
            self._force_dir = np.zeros(3, dtype=np.double)
            self._remaining_steps = 0
            self._force_active = False
            self._pending_impulse = None
        if had_effect:
            print("[推扰] 已清零当前外力/冲量")

    # ---------- 物理施力（mj_step 之前调用） ----------
    def apply(self, model, data):
        with self._lock:
            if self._base_id < 0:
                base_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, self.base_body_name
                )
                if base_id < 0:
                    raise RuntimeError(f"模型中找不到 body: {self.base_body_name}")
                self._base_id = int(base_id)
            base_id = self._base_id

            # 1) 挂起的瞬时速度冲量：只叠加一次
            if self._pending_impulse is not None:
                dv, direction = self._pending_impulse
                data.qvel[0] += dv * direction[0]
                data.qvel[1] += dv * direction[1]
                self._pending_impulse = None

            # 2) 持续外力：按物理步数递减
            if self._remaining_steps > 0:
                force = self._force_dir * self.force_gear
                data.xfrc_applied[base_id, 0:3] = force
                self._remaining_steps -= 1
                self._force_active = True
            else:
                data.xfrc_applied[base_id, 0:3] = 0.0
                self._force_active = False

    # ---------- 外力箭头（vel_arrow.draw_arrows 之后、viewer.sync 之前） ----------
    def draw_force_arrow(self, viewer, data):
        with self._lock:
            if not self._force_active:
                return
            force = self._force_dir * self.force_gear
            base_id = self._base_id
        force_norm = float(np.linalg.norm(force))
        if force_norm <= 0.0:
            return

        scn = viewer.user_scn
        if scn.ngeom >= scn.maxgeom:
            return

        if 0 <= base_id < len(data.xpos):
            start_pos = np.array(data.xpos[base_id][:3], dtype=np.double)
        else:
            start_pos = np.array(data.xpos[0][:3], dtype=np.double)
        display_norm = max(min(force_norm / 60.0 * 0.9, 1.0), 0.15)

        mat = np.zeros(9)
        target_quat = np.zeros(4)
        mujoco.mju_quatZ2Vec(target_quat, force / force_norm)
        mujoco.mju_quat2Mat(mat, target_quat)
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            type=mujoco.mjtGeom.mjGEOM_ARROW,
            size=[0.02, 0.02, display_norm],  # [height, width, length]
            pos=start_pos,
            mat=mat.flatten(),
            rgba=[1.0, 0.15, 0.15, 0.95],
        )
        scn.ngeom += 1


def load_rough_mujoco_model(xml_dir, amp_m=0.025, seed=42, half_size_m=12.0):
    """动态构建全屏连续粗糙微地形（24m × 24m hfield），返回 (model, spawn_z)。

    与 IsaacGym pure_rough（random_uniform_terrain, 0.2m 起伏尺度）物理同口径，
    同时赋予棋盘纹理与斜向光照，便于在 MuJoCo 图形界面清晰观察地表起伏。
    """
    amp_m = float(amp_m)
    if amp_m <= 0.0:
        raise ValueError(f"--rough-amp 必须为正数，当前 amp_m={amp_m}")
    half_size_m = float(half_size_m)
    # 0.1m 网格分辨率；先按 0.2m 粗网格采随机高度，再双线性平滑插值到 0.1m
    n_cells = int(round((2.0 * half_size_m) / 0.1))
    grid_n = n_cells + 1
    coarse_n = max(4, n_cells // 2 + 1)

    rng = np.random.default_rng(int(seed))
    coarse = rng.uniform(0.0, 1.0, size=(coarse_n, coarse_n))
    zoom_factor = (grid_n - 1) / float(coarse_n - 1)
    fine = ndimage.zoom(coarse, zoom_factor, order=1)
    fine = np.clip(fine[:grid_n, :grid_n], 0.0, 1.0)
    z_height = 2.0 * amp_m  # 峰谷落差 = 2 * amp_m

    xml = f"""<mujoco model="go2 rough micro-terrain scene">
  <include file="go2.xml" />

  <statistic center="0 0 0.1" extent="0.8" />

  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.25 0.25 0.25" specular="0.1 0.1 0.1" />
    <rgba haze="0.15 0.25 0.35 1" />
    <global azimuth="-130" elevation="-20" />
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
    tmp_path = os.path.join(xml_dir, f"_tmp_sim2sim_rough_{os.getpid()}.xml")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(xml)
        model = mujoco.MjModel.from_xml_path(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    model.hfield_data[:] = fine.astype(np.float32).ravel()

    # 原点周围 0.6m × 0.6m 局部最高地形高度，防止出生时脚部嵌入凹凸地面
    mid = grid_n // 2
    local_peak = float(np.max(fine[mid - 3 : mid + 4, mid - 3 : mid + 4]) * z_height)
    spawn_z = local_peak + 0.42
    return model, spawn_z


def run_mujoco(policy, cfg, plot_height=False, flat=False, rough=False, rough_amp=0.025, rough_seed=42):
    mode_ctrl = StandModeController(initial=0.0)
    vx0, vy0, yaw0 = cmd_limits_for_mode(cfg, mode_ctrl.stand_command)
    vel_arrow = VelocityArrowViewer(max_cmd=(vx0, vy0, yaw0), gears=[0.5, 1.0], key_profile="wasd")
    if vel_arrow.use_joystick:
        mode_ctrl.set_joystick(vel_arrow.joystick)
    apply_mode_cmd_limits(vel_arrow, cfg, mode_ctrl.stand_command)
    disturb_ctrl = DisturbanceController(enable_keyboard=True, dt=cfg.sim_config.dt)

    height_plotter = None
    if plot_height:
        height_plotter = BaseHeightPlotter(cfg, dt=cfg.sim_config.dt, window_s=10.0, refresh_every=10)
        height_plotter.set_mode(mode_ctrl.stand_command)

    if rough:
        xml_dir = os.path.dirname(os.path.abspath(cfg.sim_config.mujoco_model_path))
        model, spawn_z = load_rough_mujoco_model(xml_dir, amp_m=rough_amp, seed=rough_seed)
        model.opt.timestep = cfg.sim_config.dt
        data = mujoco.MjData(model)
        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        data.qpos[2] = spawn_z
        print(
            f"[rough] 全屏 24m × 24m 粗糙微地形已加载：±{rough_amp * 100:.1f} cm "
            f"(峰谷 {rough_amp * 200:.1f} cm, seed={rough_seed}, spawn_z={spawn_z:.3f}m)"
        )
    else:
        model = mujoco.MjModel.from_xml_path(cfg.sim_config.mujoco_model_path)
        model.opt.timestep = cfg.sim_config.dt
        data = mujoco.MjData(model)
        if flat:
            # scene_terrain.xml 的 floor 是无限平面；移到 (-50, -50) 避开原点附近的障碍物
            data.qpos[0] = -50.0
            data.qpos[1] = -50.0
            print("[flat] 机器人初始化在 (-50.0, -50.0) 无限平地，避开原点障碍物")
    num_actuated_joints = cfg.env.num_actions
    data.qpos[-num_actuated_joints:] = cfg.robot_config.default_dof_pos
    mujoco.mj_step(model, data)

    n_obs = cfg.env.num_single_obs  # 54
    n_hist = cfg.env.num_obs_hist  # 5 历史 + 当前 → 共 6 帧（DreamWaQ CENet）
    hist_len = n_hist + 1
    assert n_obs == 54, f"go2_stand obs 应为 54 维（分腿相位），当前 num_single_obs={n_obs}"

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 3.0
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -45
        viewer.cam.lookat[:] = np.array([data.qpos[0], data.qpos[1] - 0.25, 0.824])

        target_q = np.zeros((cfg.env.num_actions), dtype=np.double)
        action = np.zeros((cfg.env.num_actions), dtype=np.double)

        hist_obs = deque(maxlen=hist_len)
        for _ in range(hist_len):
            hist_obs.append(np.zeros([1, n_obs], dtype=np.float32))

        policy_input = np.zeros([1, n_obs * hist_len], dtype=np.float32)
        count_lowlevel = 1
        sim_step = 0
        np.set_printoptions(formatter={"float": "{:0.4f}".format})

        while True:
            step_start = time.time()
            cmd = vel_arrow.update_cmd()  # 内部 pygame.event.pump
            mode_ctrl.update()  # 手柄 A/B/Y
            if mode_ctrl.consume_changed():
                apply_mode_cmd_limits(vel_arrow, cfg, mode_ctrl.stand_command)
                if height_plotter is not None:
                    height_plotter.set_mode(mode_ctrl.stand_command)

            x_vel_cmd, y_vel_cmd, yaw_vel_cmd = float(cmd[0]), float(cmd[1]), float(cmd[2])
            stand_command = mode_ctrl.stand_command
            if stand_command != 0:
                y_vel_cmd = 0.0

            q, dq, quat, v, omega, gvec, base_pos, foot_positions, foot_forces = get_obs(data, model)

            if count_lowlevel % cfg.sim_config.decimation == 0:
                obs = np.zeros([1, n_obs], dtype=np.float32)
                # 与训练一致 54 维：
                # [0:3]ang [3:6]grav [6:9]cmd [9:21]dof_pos [21:33]dof_vel
                # [33:45]action [45:53]分腿相位sin/cos×4 [53]stand_command
                obs[0, 0:3] = omega * cfg.normalization.obs_scales.ang_vel
                obs[0, 3:6] = gvec
                obs[0, 6] = x_vel_cmd * cfg.normalization.obs_scales.lin_vel
                obs[0, 7] = y_vel_cmd * cfg.normalization.obs_scales.lin_vel
                obs[0, 8] = yaw_vel_cmd * cfg.normalization.obs_scales.ang_vel
                obs[0, 9:21] = (q - cfg.robot_config.default_dof_pos) * cfg.normalization.obs_scales.dof_pos
                obs[0, 21:33] = dq * cfg.normalization.obs_scales.dof_vel
                obs[0, 33:45] = action
                obs[0, 45:53] = _leg_clock_input(count_lowlevel, cfg)
                obs[0, 53] = stand_command

                obs = np.clip(obs, -cfg.normalization.clip_observations, cfg.normalization.clip_observations)
                hist_obs.append(obs)

                for i, frame in enumerate(hist_obs):
                    policy_input[0, i * n_obs : (i + 1) * n_obs] = frame[0, :]

                action[:] = policy(torch.tensor(policy_input))[0].detach().numpy()
                action = np.clip(action, -cfg.normalization.clip_actions, cfg.normalization.clip_actions)
                target_q = action * cfg.control.action_scale

            target_dq = np.zeros((cfg.env.num_actions), dtype=np.double)
            if sim_step < 300:
                tau = pd_control(
                    np.zeros((cfg.env.num_actions)), q, cfg.robot_config.kps,
                    target_dq, dq, cfg.robot_config.kds, cfg,
                )
            else:
                tau = pd_control(
                    target_q, q, cfg.robot_config.kps,
                    target_dq, dq, cfg.robot_config.kds, cfg,
                )
            tau = np.clip(tau, -cfg.robot_config.tau_limit, cfg.robot_config.tau_limit)
            data.ctrl = tau

            disturb_ctrl.apply(model, data)  # 必须在 mj_step 之前施力
            mujoco.mj_step(model, data)
            vel_arrow.draw_arrows(viewer, data)
            disturb_ctrl.draw_force_arrow(viewer, data)  # 速度箭头之后、sync 之前
            viewer.sync()
            if height_plotter is not None:
                height_plotter.update(data.time, float(data.qpos[2]), mode_ctrl.stand_command)

            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
            count_lowlevel += 1
            sim_step += 1

    if height_plotter is not None:
        height_plotter.close()


def build_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Deployment script.")
    parser.add_argument(
        "--load_model",
        type=str,
        default=f"{LEGGED_GYM_ROOT_DIR}/logs/go2_stand/exported/policies/policy_dwaq.pt",
        help="Run to load from.",
    )
    parser.add_argument("--terrain", action="store_true", help="terrain or plane")
    parser.add_argument(
        "--plot-height",
        action="store_true",
        help="实时绘制基座高度曲线（含当前模式期望高度）",
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help="在 (-50, -50) 无限平地初始化，避开 scene_terrain.xml 原点障碍物",
    )
    parser.add_argument(
        "--rough",
        action="store_true",
        help="加载全屏 24m × 24m 连续粗糙微地形（与训练 pure_rough 同口径）",
    )
    parser.add_argument(
        "--rough-amp",
        type=float,
        default=0.025,
        help="全屏粗糙微地形半幅高度 [m]（默认 0.025，即 ±2.5cm / 峰谷 5cm）",
    )
    parser.add_argument(
        "--rough-seed",
        type=int,
        default=42,
        help="全屏粗糙微地形随机种子（默认 42）",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()

    class Sim2simCfg(Go2_Stand_Cfg_Yu):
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

    policy = torch.jit.load(args.load_model)
    run_mujoco(
        policy,
        Sim2simCfg(),
        plot_height=args.plot_height,
        flat=args.flat,
        rough=args.rough,
        rough_amp=args.rough_amp,
        rough_seed=args.rough_seed,
    )


if __name__ == "__main__":
    main()
