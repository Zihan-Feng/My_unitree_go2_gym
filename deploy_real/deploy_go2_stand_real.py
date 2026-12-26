#!/usr/bin/env python3
"""Unitree Go2 Edu 三模式站立策略 (go2_stand / DreamWaQ) 实机部署主控制器。

架构特点：
  - 纯 Python 单进程双线程：
      * 50 Hz 策略推理主循环（支持 ONNX Runtime / TorchScript CPU 自动切换）
      * 500 Hz 独立 LowCmd 硬件发布线程（含通信超时 / 目标超时 / 电压 / 电机健康看门狗）
  - 电机端硬件位置 PD 闭环（q_des, kp=28, kd=0.7, tau=0），带 URDF 软限位与等效力矩反算裁剪
  - 完整状态机：STARTUP (保持->余弦插值->预热6帧历史) -> ARM (等待 START) -> POLICY -> DAMP_STOP
  - 遥控器防误触映射：
      * START        : 武装并启动策略（初始进入安全四足模式）
      * A            : 随时一键回四足模式 (stand_command = 0)
      * L1 + B       : 切换后腿站立 (stand_command = -1，--no-biped 时禁用)
      * L1 + Y       : 切换前腿倒立 (stand_command = +1，--no-biped 时禁用)
      * 左摇杆 / 右摇杆 : vx, vy (双足锁0), yaw_rate
      * SELECT 或 L2+B 或 Ctrl-C : 任意时刻一键阻尼急停（持续发送 1.5s）

用法示例:
  # 1. 不连真机的离线自检（校验配置、观测拼装、模型推理与延迟）
  python3 deploy_real/deploy_go2_stand_real.py --check

  # 2. 吊架首次联调（低增益 + 禁用双足）
  python3 deploy_real/deploy_go2_stand_real.py eth0 --low-gain --no-biped

  # 3. 完整三模式真机运行并录包
  python3 deploy_real/deploy_go2_stand_real.py eth0 --log-dir deploy_real/logs
"""
import argparse
import os
import signal
import sys
import threading
import time
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from common.obs_builder import (
    Go2StandObsBuilder,
    MODE_HANDSTAND,
    MODE_LEGSTAND,
    MODE_NAMES,
    MODE_QUAD,
    load_deploy_config,
)
from common.policy_runner import PolicyRunner
from common.remote_controller import KeyMap, RemoteController
from common.rotation_helper import (
    gravity_to_pitch_tilt_deg,
    projected_gravity_from_quat_wxyz,
)
from common.sdk_helper import (
    load_unitree_sdk,
    release_builtin_motion_service,
)


class SafetyStop(RuntimeError):
    """触发安全看门狗或急停时抛出，主流程立即进入阻尼停机。"""


class Go2StandRealController:
    STATE_STARTUP = "STARTUP"
    STATE_ARM = "ARM"
    STATE_POLICY = "POLICY"
    STATE_DAMP = "DAMP"

    def __init__(
        self,
        cfg: dict,
        policy: PolicyRunner,
        sdk,
        *,
        dry_run: bool = False,
        low_gain: bool = False,
        allow_biped: bool = True,
        log_dir: str = None,
    ):
        self.cfg = cfg
        self.policy = policy
        self.sdk = sdk
        self.dry_run = bool(dry_run)
        self.low_gain = bool(low_gain)
        self.allow_biped = bool(allow_biped)
        self.log_dir = log_dir

        self.mapping = list(cfg["leg_joint2motor_idx"])
        self.default_dof_pos = np.asarray(cfg["default_dof_pos"], dtype=np.float32)
        self.joint_lower = np.asarray(cfg["joint_pos_lower"], dtype=np.float32)
        self.joint_upper = np.asarray(cfg["joint_pos_upper"], dtype=np.float32)
        self.torque_limits = np.asarray(cfg["torque_limits"], dtype=np.float32)
        self.clip_by_torque_enabled = bool(cfg.get("clip_by_torque_limit", True))
        self.policy_kps = np.asarray(
            cfg["low_gain_kps"] if self.low_gain else cfg["kps"], dtype=np.float32
        )
        self.policy_kds = np.asarray(
            cfg["low_gain_kds"] if self.low_gain else cfg["kds"], dtype=np.float32
        )
        self.startup_kps = np.asarray(cfg["startup_kps"], dtype=np.float32)
        self.startup_kds = np.asarray(cfg["startup_kds"], dtype=np.float32)

        self.control_dt = float(cfg["control_dt"])
        self.lowcmd_dt = float(cfg["lowcmd_dt"])
        self.action_scale = float(cfg["action_scale"])
        self.clip_actions = float(cfg["clip_actions"])
        self.damping_kd = float(cfg["damping_kd"])
        self.safety_cfg = cfg["safety"]

        self.obs_builder = Go2StandObsBuilder(cfg)
        self.remote = RemoteController()

        # 线程同步与状态快照
        self._state_lock = threading.Lock()
        self._cmd_lock = threading.Lock()
        self._latest_state = None
        self._last_state_time = 0.0
        self._baseline_lost = None
        self._low_voltage_since = None

        # 50 Hz -> 500 Hz 共享命令快照
        self._mode_state = self.STATE_STARTUP
        self._target_q = self.default_dof_pos.copy()
        self._desired_kps = np.zeros(12, dtype=np.float32)
        self._desired_kds = np.full(12, self.damping_kd, dtype=np.float32)
        self._damping_active = True
        self._last_target_time = 0.0
        self._watchdog_error = None

        # 策略运行态
        self.stand_command = MODE_QUAD
        self._last_action = np.zeros(12, dtype=np.float32)
        self._cmd_vel = np.zeros(3, dtype=np.float32)
        self._pitch_trim_deg = 0.0
        self._trim_cfg = dict(cfg.get("sim2real_trim") or {})
        self._policy_step_idx = 0
        self._policy_start_time = 0.0
        self._consecutive_late = 0
        self.late_policy_steps = 0
        self.late_lowcmd_steps = 0

        # 底层 DDS 句柄与发布线程
        self._low_cmd = self.sdk.LowCmdDefault()
        self.sdk.init_low_cmd(self._low_cmd)
        self._crc = self.sdk.CRC()
        self._publisher = None
        self._subscriber = None
        self._writer_stop = threading.Event()
        self._writer_thread = None

        # 可选遥测记录
        self._telemetry = [] if self.log_dir else None

    # -------------------- DDS 通信与 500 Hz 发布线程 --------------------

    def init_dds(self, iface: str):
        self.sdk.ChannelFactoryInitialize(int(self.cfg.get("domain_id", 0)), iface)
        if not self.dry_run:
            self._publisher = self.sdk.ChannelPublisher(
                self.cfg["lowcmd_topic"], self.sdk.LowCmdGo
            )
            self._publisher.Init()
        self._subscriber = self.sdk.ChannelSubscriber(
            self.cfg["lowstate_topic"], self.sdk.LowStateGo
        )
        self._subscriber.Init(self._on_low_state, 10)

    def _on_low_state(self, msg):
        now = time.monotonic()
        with self._state_lock:
            self._latest_state = msg
            self._last_state_time = now
        try:
            self.remote.set(msg.wireless_remote)
        except Exception:
            pass

    def _read_state_snapshot(self):
        with self._state_lock:
            msg = self._latest_state
            t_rx = self._last_state_time
        if msg is None:
            return None

        q = np.array([msg.motor_state[m].q for m in self.mapping], dtype=np.float32)
        dq = np.array([msg.motor_state[m].dq for m in self.mapping], dtype=np.float32)
        tau_est = np.array(
            [getattr(msg.motor_state[m], "tau_est", 0.0) for m in self.mapping],
            dtype=np.float32,
        )
        temps = np.array(
            [int(msg.motor_state[m].temperature) for m in self.mapping], dtype=np.int32
        )
        losts = np.array(
            [int(msg.motor_state[m].lost) for m in self.mapping], dtype=np.int32
        )
        quat = np.array(msg.imu_state.quaternion, dtype=np.float32)
        omega = np.array(msg.imu_state.gyroscope, dtype=np.float32)
        vbat = float(getattr(msg, "power_v", float("nan")))
        return {
            "t_rx": t_rx,
            "q": q,
            "dq": dq,
            "tau_est": tau_est,
            "temps": temps,
            "losts": losts,
            "quat": quat,
            "omega": omega,
            "vbat": vbat,
        }

    def wait_for_low_state(self, timeout_s: float = 10.0) -> dict:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            snap = self._read_state_snapshot()
            if snap is not None:
                self._baseline_lost = snap["losts"].copy()
                return snap
            time.sleep(0.01)
        raise TimeoutError(f"等待 {self.cfg['lowstate_topic']} 超时 ({timeout_s:.1f}s)")

    def _check_hardware_health(self, snap: dict, now: float):
        """检查通信超时、电机温度、丢包增量与电池连续欠压。返回错误字符串或 None。"""
        sc = self.safety_cfg
        state_age = now - snap["t_rx"]
        if state_age > float(sc["state_timeout_s"]):
            return f"LowState 通信超时 ({state_age * 1000.0:.0f} ms)"

        if not (np.all(np.isfinite(snap["q"])) and np.all(np.isfinite(snap["dq"]))):
            return "关节状态出现 NaN/Inf"

        if self._baseline_lost is not None:
            lost_inc = int(np.max(snap["losts"] - self._baseline_lost))
            if lost_inc > int(sc["max_motor_lost_increment"]):
                return f"电机通信丢包增量异常 (+{lost_inc})"

        zero_temp_cnt = int(np.sum(snap["temps"] == 0))
        if zero_temp_cnt > int(sc["max_zero_temp_motors"]):
            return f"{zero_temp_cnt} 个电机温度同时归零（状态失效）"

        max_temp = int(np.max(snap["temps"]))
        if max_temp >= int(sc["max_motor_temp_c"]):
            return f"电机过温保护 ({max_temp}°C >= {sc['max_motor_temp_c']}°C)"

        vbat = snap["vbat"]
        if np.isfinite(vbat) and vbat > 1.0:
            if vbat < float(sc["min_battery_voltage"]):
                if self._low_voltage_since is None:
                    self._low_voltage_since = now
                elif now - self._low_voltage_since >= float(sc["low_voltage_hold_s"]):
                    return f"电池持续欠压 ({vbat:.2f} V < {sc['min_battery_voltage']} V)"
            else:
                self._low_voltage_since = None

        return None

    def _fill_damping_cmd_locked(self):
        self._damping_active = True
        self._mode_state = self.STATE_DAMP
        for m in self.mapping:
            motor = self._low_cmd.motor_cmd[m]
            motor.mode = 0x00 if self.dry_run else 0x01
            motor.q = 0.0
            motor.dq = 0.0
            motor.kp = 0.0
            motor.kd = 0.0 if self.dry_run else float(self.damping_kd)
            motor.tau = 0.0

    def clip_target_by_torque_limit(
        self,
        target_q: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        kps: np.ndarray,
        kds: np.ndarray,
    ) -> np.ndarray:
        """软件等效扭矩反算限幅（参考 quad_deploy/robot_go2_sdk.py）。

        保证电机端位置 PD 产生的理论力矩 tau = kp*(q_des - q) - kd*dq
        始终位于 [-torque_limits, +torque_limits] 内，再叠加 URDF 软限位。
        """
        out = np.asarray(target_q, dtype=np.float32).copy()
        if self.clip_by_torque_enabled:
            active = kps > 1e-3
            if np.any(active):
                p_low = -self.torque_limits[active] + kds[active] * dq[active]
                p_high = self.torque_limits[active] + kds[active] * dq[active]
                q_low = q[active] + p_low / kps[active]
                q_high = q[active] + p_high / kps[active]
                out[active] = np.clip(out[active], q_low, q_high)
        return np.clip(out, self.joint_lower, self.joint_upper).astype(np.float32)

    def _set_position_target(self, target_q: np.ndarray, kps: np.ndarray, kds: np.ndarray, mode_state: str):
        clipped_q = np.clip(target_q, self.joint_lower, self.joint_upper).astype(np.float32)
        with self._cmd_lock:
            if self._watchdog_error is not None:
                return
            self._mode_state = mode_state
            self._damping_active = False
            self._target_q[:] = clipped_q
            self._desired_kps[:] = kps
            self._desired_kds[:] = kds
            self._last_target_time = time.monotonic()

    def _publish_lowcmd_once(self):
        now = time.monotonic()
        snap = self._read_state_snapshot()
        with self._cmd_lock:
            if self.remote.is_estop_triggered() and self._watchdog_error is None:
                self._watchdog_error = "遥控器急停触发 (SELECT 或 L2+B)"
                self._fill_damping_cmd_locked()
                print(f"\n[ESTOP] {self._watchdog_error} -> 500 Hz 线程立即切阻尼！", flush=True)
            elif snap is not None and self._watchdog_error is None:
                err = self._check_hardware_health(snap, now)
                if err is None and self._mode_state == self.STATE_POLICY:
                    target_age = now - self._last_target_time
                    if target_age > float(self.safety_cfg["target_timeout_s"]):
                        err = f"50 Hz 策略主循环卡顿 ({target_age * 1000.0:.0f} ms)"
                if err is not None:
                    self._watchdog_error = err
                    self._fill_damping_cmd_locked()
                    print(f"\n[WATCHDOG] {err} -> 500 Hz 线程自主切阻尼！", flush=True)

            if self.dry_run:
                # 硬件级干跑：始终强制 mode=0x00（电机不上电使能），零风险验证全链路
                for i, motor_id in enumerate(self.mapping):
                    motor = self._low_cmd.motor_cmd[motor_id]
                    motor.mode = 0x00
                    motor.q = float(self._target_q[i])
                    motor.dq = 0.0
                    motor.kp = 0.0
                    motor.kd = 0.0
                    motor.tau = 0.0
            elif self._damping_active:
                self._fill_damping_cmd_locked()
            else:
                if snap is not None:
                    safe_q = self.clip_target_by_torque_limit(
                        self._target_q, snap["q"], snap["dq"], self._desired_kps, self._desired_kds
                    )
                else:
                    safe_q = np.clip(self._target_q, self.joint_lower, self.joint_upper)
                for i, motor_id in enumerate(self.mapping):
                    motor = self._low_cmd.motor_cmd[motor_id]
                    motor.mode = 0x01
                    motor.q = float(safe_q[i])
                    motor.dq = 0.0
                    motor.kp = float(self._desired_kps[i])
                    motor.kd = float(self._desired_kds[i])
                    motor.tau = 0.0

            self._low_cmd.crc = self._crc.Crc(self._low_cmd)
            if self._publisher is not None:
                self._publisher.Write(self._low_cmd)

    def _writer_loop(self):
        next_t = time.monotonic()
        while not self._writer_stop.is_set():
            self._publish_lowcmd_once()
            next_t += self.lowcmd_dt
            rem = next_t - time.monotonic()
            if rem > 0:
                time.sleep(rem)
            else:
                self.late_lowcmd_steps += 1
                next_t = time.monotonic()

    def start_lowcmd_writer(self):
        self._writer_stop.clear()
        self._writer_thread = threading.Thread(
            target=self._writer_loop, name="lowcmd_500hz", daemon=True
        )
        self._writer_thread.start()

    def stop_lowcmd_writer(self):
        self._writer_stop.set()
        if self._writer_thread is not None:
            self._writer_thread.join(timeout=1.0)
            self._writer_thread = None

    def _raise_if_tripped(self):
        with self._cmd_lock:
            err = self._watchdog_error
        if err is not None:
            raise SafetyStop(err)
        if self.remote.is_estop_triggered():
            raise SafetyStop("遥控器急停触发 (SELECT 或 L2+B)")

    # -------------------- 状态机各阶段 --------------------

    def run_startup_and_arm(self):
        """STARTUP: 保持现姿态 -> 余弦平滑插值到默认四足站姿 -> 等待 START。"""
        snap = self._read_state_snapshot()
        start_q = snap["q"].copy()
        hold_s = float(self.cfg["startup_hold_s"])
        ramp_s = float(self.cfg["startup_ramp_s"])
        stand_s = float(self.cfg["startup_stand_s"])

        print(f"[STARTUP] 1/3 保持当前姿态 {hold_s:.1f}s...")
        self._hold_pose_for(start_q, hold_s)

        print(f"[STARTUP] 2/3 用 {ramp_s:.1f}s 余弦平滑插值到默认四足站姿...")
        steps = max(1, int(round(ramp_s / self.control_dt)))
        for k in range(1, steps + 1):
            self._raise_if_tripped()
            alpha = 0.5 * (1.0 - np.cos(np.pi * k / steps))
            q_interp = (1.0 - alpha) * start_q + alpha * self.default_dof_pos
            self._set_position_target(
                q_interp, self.startup_kps, self.startup_kds, self.STATE_STARTUP
            )
            time.sleep(self.control_dt)

        print(f"[STARTUP] 3/3 稳定站姿 {stand_s:.1f}s...")
        self._hold_pose_for(self.default_dof_pos, stand_s)

        # 清除启动期间误触的按键锁存
        self.remote.clear_latches()
        print(
            "\n[ARM] 机器人已就绪！\n"
            "  - 按遥控器 [START] 启动 RL 策略（初始进入四足模式）\n"
            "  - 按 [SELECT] 或 [L2+B] 或 Ctrl-C 随时阻尼急停\n"
            f"  - 当前配置: low_gain={self.low_gain}, allow_biped={self.allow_biped}"
        )
        while True:
            self._raise_if_tripped()
            self._set_position_target(
                self.default_dof_pos, self.startup_kps, self.startup_kds, self.STATE_ARM
            )
            if self.remote.is_pressed(KeyMap.start):
                break
            time.sleep(self.control_dt)

        # 预填 6 帧观测历史，避免首帧全零导致抽搐
        snap = self._read_state_snapshot()
        gvec = projected_gravity_from_quat_wxyz(snap["quat"])
        self.stand_command = MODE_QUAD
        self._last_action = np.zeros(12, dtype=np.float32)
        self._cmd_vel = np.zeros(3, dtype=np.float32)
        self._policy_step_idx = 0
        self._policy_start_time = time.monotonic()
        self.obs_builder.warmup_fill(
            omega=snap["omega"],
            gvec=gvec,
            q=snap["q"],
            dq=snap["dq"],
            stand_command=self.stand_command,
        )
        self.remote.clear_latches()
        print(
            "\n[POLICY] RL 策略已接管！(50 Hz)\n"
            "  按键: [A]=四足 | [L1+B]=后腿站立 | [L1+Y]=前腿倒立 | [SELECT]/[L2+B]=急停"
        )

    def _hold_pose_for(self, pose_q: np.ndarray, duration_s: float):
        steps = max(1, int(round(duration_s / self.control_dt)))
        for _ in range(steps):
            self._raise_if_tripped()
            self._set_position_target(
                pose_q, self.startup_kps, self.startup_kds, self.STATE_STARTUP
            )
            time.sleep(self.control_dt)

    def _update_remote_commands(self):
        """解析摇杆速度与安全防误触三模式切换。"""
        # 1. 解析摇杆原始指令并套死区
        lx, ly, rx, _ = self.remote.sticks_snapshot()
        dz = float(self.cfg["stick_deadzone"])
        lx = 0.0 if abs(lx) < dz else lx
        ly = 0.0 if abs(ly) < dz else ly
        rx = 0.0 if abs(rx) < dz else rx

        # 2. 模式切换（L2 未按下才处理，彻底与 L2+B 急停隔离）
        l2_down = self.remote.is_down(KeyMap.L2)
        l1_down = self.remote.is_down(KeyMap.L1)
        a_pressed = self.remote.is_pressed(KeyMap.A)
        b_pressed = self.remote.is_pressed(KeyMap.B)
        y_pressed = self.remote.is_pressed(KeyMap.Y)

        if not l2_down:
            if a_pressed and self.stand_command != MODE_QUAD:
                self.stand_command = MODE_QUAD
                self._cmd_vel[:] = 0.0
                print(f"\n[MODE] -> {MODE_NAMES[0]} (stand_command=0)", flush=True)
            elif l1_down and b_pressed:
                self._try_switch_biped(MODE_HANDSTAND, lx, ly, rx)
            elif l1_down and y_pressed:
                self._try_switch_biped(MODE_LEGSTAND, lx, ly, rx)

        # 3. 按当前模式映射速度上限 + 一阶平滑
        limits = (
            self.cfg["cmd_limits_quad"]
            if self.stand_command == MODE_QUAD
            else self.cfg["cmd_limits_biped"]
        )
        signs = self.cfg["stick_sign"]
        raw_vx = ly * float(signs["vx"]) * float(limits["lin_vel_x"])
        raw_vy = (
            0.0
            if self.stand_command != MODE_QUAD
            else lx * float(signs["vy"]) * float(limits["lin_vel_y"])
        )
        raw_yaw = rx * float(signs["yaw"]) * float(limits["ang_vel_yaw"])
        target_vel = np.array([raw_vx, raw_vy, raw_yaw], dtype=np.float32)

        alpha = float(self.cfg["cmd_smooth_alpha"])
        self._cmd_vel = (1.0 - alpha) * self._cmd_vel + alpha * target_vel
        if self.stand_command != MODE_QUAD:
            self._cmd_vel[1] = 0.0

    def _try_switch_biped(self, target_mode: float, lx: float, ly: float, rx: float):
        if not self.allow_biped:
            print("\n[MODE] 已开启 --no-biped，已拦截双足切换请求。", flush=True)
            return
        max_stick = max(abs(lx), abs(ly), abs(rx))
        max_cmd_norm = float(np.max(np.abs(self._cmd_vel)))
        gate = float(self.cfg["biped_switch_max_cmd"])
        if max_stick > gate or max_cmd_norm > gate:
            print(
                f"\n[MODE] 切入双足前请松开摇杆回中 (stick={max_stick:.2f}, cmd={max_cmd_norm:.2f} > {gate:.2f})",
                flush=True,
            )
            return
        if self.stand_command != target_mode:
            self.stand_command = float(target_mode)
            self._cmd_vel[:] = 0.0
            print(
                f"\n[MODE] -> {MODE_NAMES[int(target_mode)]} (stand_command={int(target_mode)})",
                flush=True,
            )

    def step_policy_once(self) -> dict:
        """执行单拍 50 Hz 策略闭环，返回本拍诊断信息（便于单元测试与遥测）。"""
        self._raise_if_tripped()
        snap = self._read_state_snapshot()
        if snap is None:
            raise SafetyStop("LowState 缺失")

        gvec = projected_gravity_from_quat_wxyz(snap["quat"])
        if not (np.all(np.isfinite(gvec)) and np.all(np.isfinite(snap["omega"]))):
            raise SafetyStop("IMU 数据出现 NaN/Inf")

        # 三模式安全保护：绝不限制 pitch（±90° 正常），仅拦截严重侧翻与关节超速
        sc = self.safety_cfg
        if sc.get("check_tilt_in_policy", True):
            if abs(float(gvec[1])) > float(sc["max_abs_gvec_y"]):
                raise SafetyStop(
                    f"机身侧倾超限 |gvec[1]|={abs(float(gvec[1])):.3f} > {sc['max_abs_gvec_y']}"
                )
        max_dq = float(np.max(np.abs(snap["dq"])))
        if max_dq > float(sc["max_joint_speed"]):
            raise SafetyStop(
                f"关节转速超限 max|dq|={max_dq:.2f} > {sc['max_joint_speed']} rad/s"
            )

        self._update_remote_commands()

        # Sim2Real 俯仰零点与零速微偏平滑补偿（仅作用于策略观测，不改原始安全监控与遥测 pitch）
        if self.stand_command == MODE_HANDSTAND:
            target_trim = float(self._trim_cfg.get("handstand_pitch_trim_deg", 0.0))
            vx_bias = float(self._trim_cfg.get("handstand_vx_bias", 0.0))
        elif self.stand_command == MODE_LEGSTAND:
            target_trim = float(self._trim_cfg.get("legstand_pitch_trim_deg", 0.0))
            vx_bias = float(self._trim_cfg.get("legstand_vx_bias", 0.0))
        else:
            target_trim = 0.0
            vx_bias = float(self._trim_cfg.get("quad_vx_bias", 0.0))

        self._pitch_trim_deg = 0.9 * self._pitch_trim_deg + 0.1 * target_trim
        if abs(self._pitch_trim_deg) > 1e-4:
            rad = np.radians(self._pitch_trim_deg)
            c, s = float(np.cos(rad)), float(np.sin(rad))
            gvec_obs = np.array(
                [c * gvec[0] - s * gvec[2], gvec[1], s * gvec[0] + c * gvec[2]],
                dtype=np.float32,
            )
        else:
            gvec_obs = gvec

        cmd_vel_obs = self._cmd_vel.copy()
        cmd_vel_obs[0] += vx_bias

        self._policy_step_idx += 1
        phase_time_s = self._policy_step_idx * self.control_dt
        obs_hist = self.obs_builder.push_and_pack(
            omega=snap["omega"],
            gvec=gvec_obs,
            cmd_vel=cmd_vel_obs,
            q=snap["q"],
            dq=snap["dq"],
            prev_action=self._last_action,
            phase_time_s=phase_time_s,
            stand_command=self.stand_command,
        )

        t_inf0 = time.perf_counter()
        raw_action = self.policy.infer(obs_hist)
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0

        if raw_action.shape != (12,) or not np.all(np.isfinite(raw_action)):
            raise SafetyStop("策略输出包含 NaN/Inf 或维度错误")
        max_act = float(np.max(np.abs(raw_action)))
        if max_act > float(sc["max_abs_action"]):
            raise SafetyStop(
                f"策略动作幅值异常 max|a|={max_act:.2f} > {sc['max_abs_action']}"
            )

        clipped_action = np.clip(raw_action, -self.clip_actions, self.clip_actions)
        self._last_action = clipped_action.astype(np.float32)

        # 启动后前 blend_in_s 秒平滑混入策略动作，消除切换瞬间阶跃
        blend_in_s = float(self.cfg.get("blend_in_s", 0.5))
        if blend_in_s > 0.0:
            elapsed = self._policy_step_idx * self.control_dt
            blend = min(1.0, elapsed / blend_in_s)
        else:
            blend = 1.0

        target_q = self.default_dof_pos + blend * self.action_scale * self._last_action
        self._set_position_target(
            target_q, self.policy_kps, self.policy_kds, self.STATE_POLICY
        )

        pitch_deg, tilt_deg = gravity_to_pitch_tilt_deg(gvec)
        info = {
            "t": phase_time_s,
            "mode": int(self.stand_command),
            "cmd_vel": self._cmd_vel.copy(),
            "q": snap["q"].copy(),
            "dq": snap["dq"].copy(),
            "target_q": np.clip(target_q, self.joint_lower, self.joint_upper),
            "action": self._last_action.copy(),
            "gvec": gvec.copy(),
            "pitch_deg": pitch_deg,
            "tilt_deg": tilt_deg,
            "vbat": snap["vbat"],
            "infer_ms": infer_ms,
        }
        if self._telemetry is not None:
            self._telemetry.append(info)
        return info

    def run_policy_loop(self):
        next_t = time.monotonic()
        max_late = int(self.safety_cfg["max_consecutive_late_steps"])
        while True:
            info = self.step_policy_once()
            if self._policy_step_idx % 25 == 0:  # 每 0.5s 打印一行精简状态
                print(
                    f"[t={info['t']:6.1f}s] mode={info['mode']:+d} | "
                    f"cmd=({info['cmd_vel'][0]:+.2f},{info['cmd_vel'][1]:+.2f},{info['cmd_vel'][2]:+.2f}) | "
                    f"pitch={info['pitch_deg']:+6.1f}° tilt={info['tilt_deg']:+5.1f}° | "
                    f"Vbat={info['vbat']:4.1f}V | infer={info['infer_ms']:.2f}ms",
                    flush=True,
                )

            next_t += self.control_dt
            rem = next_t - time.monotonic()
            if rem > 0:
                self._consecutive_late = 0
                time.sleep(rem)
            else:
                self.late_policy_steps += 1
                self._consecutive_late += 1
                if self._consecutive_late >= max_late:
                    raise SafetyStop(
                        f"50 Hz 主循环连续超时 {self._consecutive_late} 拍"
                    )
                next_t = time.monotonic()

    def damping_stop(self, duration_s: float = None):
        dur = float(self.cfg["damping_stop_s"] if duration_s is None else duration_s)
        print(f"\n[DAMP_STOP] 发送阻尼保护命令 (kd={self.damping_kd}) 持续 {dur:.1f}s...", flush=True)
        with self._cmd_lock:
            self._fill_damping_cmd_locked()
        t0 = time.monotonic()
        while time.monotonic() - t0 < dur:
            if self._writer_thread is None or not self._writer_thread.is_alive():
                self._publish_lowcmd_once()
            time.sleep(0.02)

    def save_telemetry(self):
        if not self._telemetry or not self.log_dir:
            return None
        os.makedirs(self.log_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(self.log_dir, f"go2_stand_real_{stamp}.npz")
        np.savez_compressed(
            out_path,
            t=np.array([x["t"] for x in self._telemetry], dtype=np.float32),
            mode=np.array([x["mode"] for x in self._telemetry], dtype=np.int8),
            cmd_vel=np.array([x["cmd_vel"] for x in self._telemetry], dtype=np.float32),
            q=np.array([x["q"] for x in self._telemetry], dtype=np.float32),
            dq=np.array([x["dq"] for x in self._telemetry], dtype=np.float32),
            target_q=np.array([x["target_q"] for x in self._telemetry], dtype=np.float32),
            action=np.array([x["action"] for x in self._telemetry], dtype=np.float32),
            gvec=np.array([x["gvec"] for x in self._telemetry], dtype=np.float32),
            pitch_deg=np.array([x["pitch_deg"] for x in self._telemetry], dtype=np.float32),
            tilt_deg=np.array([x["tilt_deg"] for x in self._telemetry], dtype=np.float32),
            infer_ms=np.array([x["infer_ms"] for x in self._telemetry], dtype=np.float32),
        )
        print(f"[LOG] 遥测数据已保存: {out_path} ({len(self._telemetry)} frames)")
        return out_path


def load_policy_runner(cfg: dict, cli_model: str = None) -> PolicyRunner:
    """加载策略推理器；若未显式指定 --model 且本机缺 onnxruntime，自动回退到 .pt。"""
    in_dim = int(cfg["num_single_obs"]) * (int(cfg["num_obs_hist"]) + 1)
    out_dim = int(cfg["num_actions"])
    primary = cfg["resolved_policy_path"]
    try:
        return PolicyRunner(primary, input_dim=in_dim, output_dim=out_dim)
    except ImportError as exc:
        if cli_model or not primary.lower().endswith(".onnx"):
            raise
        from common.obs_builder import resolve_policy_path

        fb_cfg = dict(cfg)
        fb_cfg["policy_path"] = None
        fallback_pt = resolve_policy_path(fb_cfg, cfg["cfg_path"], cli_model=None)
        print(
            f"[WARN] 未检测到 onnxruntime ({exc.args[0].splitlines()[0]})，"
            f"自动回退至 TorchScript: {fallback_pt}",
            flush=True,
        )
        return PolicyRunner(fallback_pt, input_dim=in_dim, output_dim=out_dim)


def run_offline_check(cfg: dict, cli_model: str = None) -> int:
    """不连接真机的全链路干跑自检（YAML 红线 + 54×6 观测 + 推理延迟）。"""
    policy = load_policy_runner(cfg, cli_model=cli_model)
    builder = Go2StandObsBuilder(cfg)
    gvec = projected_gravity_from_quat_wxyz([1.0, 0.0, 0.0, 0.0])
    builder.warmup_fill(
        omega=np.zeros(3, dtype=np.float32),
        gvec=gvec,
        q=cfg["default_dof_pos"],
        dq=np.zeros(12, dtype=np.float32),
        stand_command=MODE_QUAD,
    )
    obs_hist = builder.push_and_pack(
        omega=np.zeros(3, dtype=np.float32),
        gvec=gvec,
        cmd_vel=np.zeros(3, dtype=np.float32),
        q=cfg["default_dof_pos"],
        dq=np.zeros(12, dtype=np.float32),
        prev_action=np.zeros(12, dtype=np.float32),
        phase_time_s=0.02,
        stand_command=MODE_QUAD,
    )
    action = policy.infer(obs_hist)
    if action.shape != (12,) or not np.all(np.isfinite(action)):
        raise RuntimeError(f"模型推理输出异常: {action}")
    avg_ms = policy.benchmark(iters=50)
    print(f"config  : {cfg['cfg_path']}")
    print(f"model   : {policy.model_path} (backend={policy.backend})")
    print(f"input   : obs_history {obs_hist.shape}, gvec_level={gvec.tolist()}")
    print(f"output  : action {action.shape}, max|a|={np.max(np.abs(action)):.4f}")
    print(f"latency : {avg_ms:.3f} ms / step (50 Hz 预算 20.0 ms)")
    print("deployment check: OK (no robot connection was opened)")
    return 0


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Unitree Go2 Edu 三模式站立策略 (go2_stand) 实机部署控制器"
    )
    parser.add_argument(
        "iface",
        nargs="?",
        default=None,
        help="连接 Go2 的网卡名称（例如 eth0；--check 模式可省略）",
    )
    parser.add_argument(
        "--config",
        default=os.path.join(_THIS_DIR, "configs", "go2_stand_real.yaml"),
        help="部署配置文件路径",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="覆盖策略权重路径（支持 .onnx 或 .pt，自动切换后端）",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="离线自检模式：校验配置、观测与模型推理，绝不连接机器人",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="真机硬件级干跑：连接 rt/lowstate 跑完整推理与状态机，但强制 motor.mode=0x00（电机不上力、不关 sport_mode）",
    )
    parser.add_argument(
        "--low-gain",
        action="store_true",
        help="吊架首次测试温和 PD 模式（kp=20, kd=0.6）",
    )
    parser.add_argument(
        "--no-biped",
        action="store_true",
        help="禁止切换后腿站立/前腿倒立，仅允许四足模式（首测推荐）",
    )
    parser.add_argument(
        "--skip-release",
        action="store_true",
        help="跳过自动释放内置 sport_mode（若已手动关闭运控）",
    )
    parser.add_argument(
        "--no-stand-down",
        action="store_true",
        help="释放 sport_mode 前不发送 StandDown()（例如机器狗已挂在吊架悬空时使用）",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="可选：保存实机遥测 .npz 的目录",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    cfg = load_deploy_config(args.config, cli_model=args.model)

    if args.check:
        sys.exit(run_offline_check(cfg, cli_model=args.model))

    if not args.iface:
        print("错误：实机运行必须指定网卡名（如 eth0），或使用 --check 进行离线自检。", file=sys.stderr)
        sys.exit(2)

    policy = load_policy_runner(cfg, cli_model=args.model)
    avg_ms = policy.benchmark(iters=30)
    motor_banner = (
        "MOTOR DISABLED (dry_run, motor.mode=0x00, sport_mode 保持不关闭)"
        if args.dry_run
        else f"MOTOR ENABLED (low_gain={args.low_gain}, allow_biped={not args.no_biped}, clip_torque={cfg.get('clip_by_torque_limit', True)})"
    )
    print(
        "\n========== Go2 Stand Real Controller ==========\n"
        f"  iface   : {args.iface}\n"
        f"  model   : {policy.model_path} ({policy.backend}, {avg_ms:.2f} ms/step)\n"
        f"  mode    : {motor_banner}\n"
        "===============================================\n",
        flush=True,
    )

    sdk = load_unitree_sdk()
    ctrl = Go2StandRealController(
        cfg,
        policy,
        sdk,
        dry_run=args.dry_run,
        low_gain=args.low_gain,
        allow_biped=not args.no_biped,
        log_dir=args.log_dir,
    )

    def _sig_handler(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    try:
        ctrl.init_dds(args.iface)
        if not args.skip_release and not args.dry_run:
            release_builtin_motion_service(stand_down_first=not args.no_stand_down)
        elif args.dry_run:
            print("[DRY-RUN] 跳过释放 sport_mode，且不向 rt/lowcmd 发布数据包（杜绝与原厂运控抢总线抖动）。")
        print(f"[INIT] 等待 {cfg['lowstate_topic']}...")
        snap = ctrl.wait_for_low_state(timeout_s=10.0)
        print(
            f"[INIT] 已收到 LowState | Vbat={snap['vbat']:.2f}V | "
            f"max_temp={int(np.max(snap['temps']))}°C"
        )
        ctrl.start_lowcmd_writer()
        ctrl.run_startup_and_arm()
        ctrl.run_policy_loop()
    except (KeyboardInterrupt, SafetyStop) as exc:
        print(f"\n[STOP] 退出原因: {exc}")
    finally:
        try:
            ctrl.damping_stop()
        except Exception as exc:
            print(f"[WARN] 阻尼停机异常: {exc}", file=sys.stderr)
        ctrl.stop_lowcmd_writer()
        ctrl.save_telemetry()
        print(
            f"[STATS] late_policy_steps={ctrl.late_policy_steps}, "
            f"late_lowcmd_steps={ctrl.late_lowcmd_steps}"
        )


if __name__ == "__main__":
    main()
