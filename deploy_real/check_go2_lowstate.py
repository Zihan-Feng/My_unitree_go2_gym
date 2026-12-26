#!/usr/bin/env python3
"""Stage 0：Go2 Edu 纯只读硬件诊断工具（绝不发送任何 LowCmd、不关闭 sport_mode）。

用于首次上机前 100% 安全地核验：
  1. DDS 通信链路是否正常、LowState 刷新频率；
  2. 12 个关节映射后（FL/FR/RL/RR）的角度、方向与电机温度/lost；
  3. IMU 角速度、四元数与重力投影 gvec（水平应接近 [0, 0, -1]，手动抬起前身 gvec[0] 应变负）；
  4. 遥控器摇杆 (lx/ly/rx/ry) 方向与按键 (START/SELECT/L1/L2/A/B/Y) 解析是否正确。

用法（在 Jetson Orin 上运行，常见网卡名 eth0 或 lo/enP8p1s0，用 ip addr 查看）:
    python3 deploy_real/check_go2_lowstate.py eth0
"""
import argparse
import os
import sys
import time
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from common.obs_builder import load_deploy_config
from common.remote_controller import RemoteController
from common.rotation_helper import (
    gravity_to_pitch_tilt_deg,
    projected_gravity_from_quat_wxyz,
)
from common.sdk_helper import load_unitree_sdk


LEG_NAMES = ("FL", "FR", "RL", "RR")


def main():
    parser = argparse.ArgumentParser(description="Stage 0: Go2 LowState 只读硬件诊断")
    parser.add_argument("iface", help="连接 Go2 的网卡名称（例如 eth0 / enp5s0）")
    parser.add_argument(
        "--config",
        default=os.path.join(_THIS_DIR, "configs", "go2_stand_real.yaml"),
        help="配置文件路径",
    )
    parser.add_argument("--hz", type=float, default=2.0, help="终端刷新频率 (Hz)")
    args = parser.parse_args()

    cfg = load_deploy_config(args.config)
    sdk = load_unitree_sdk()
    remote = RemoteController()
    mapping = cfg["leg_joint2motor_idx"]

    latest = {"msg": None, "count": 0, "t_last": 0.0}

    def on_low_state(msg):
        latest["msg"] = msg
        latest["count"] += 1
        latest["t_last"] = time.monotonic()
        try:
            remote.set(msg.wireless_remote)
        except Exception:
            pass

    print(f"[STAGE-0] 只读诊断启动 | iface={args.iface} | topic={cfg['lowstate_topic']}")
    print("[STAGE-0] 安全保证：本脚本绝不发布 LowCmd，绝不关闭 sport_mode。")
    sdk.ChannelFactoryInitialize(int(cfg.get("domain_id", 0)), args.iface)
    sub = sdk.ChannelSubscriber(cfg["lowstate_topic"], sdk.LowStateGo)
    sub.Init(on_low_state, 10)

    print("[STAGE-0] 等待 rt/lowstate 数据（Ctrl-C 退出）...")
    t0 = time.monotonic()
    prev_count = 0
    prev_t = t0

    try:
        while True:
            time.sleep(1.0 / max(args.hz, 0.5))
            msg = latest["msg"]
            now = time.monotonic()
            if msg is None:
                print(f"  等待中... ({now - t0:.1f}s) 若超过 5s 无数据，请检查网线与网卡名 {args.iface}")
                continue

            dt = max(now - prev_t, 1e-6)
            rx_hz = (latest["count"] - prev_count) / dt
            prev_count = latest["count"]
            prev_t = now
            age_ms = (now - latest["t_last"]) * 1000.0

            q = np.array([msg.motor_state[m].q for m in mapping], dtype=np.float32)
            dq = np.array([msg.motor_state[m].dq for m in mapping], dtype=np.float32)
            temps = [int(msg.motor_state[m].temperature) for m in mapping]
            losts = [int(msg.motor_state[m].lost) for m in mapping]

            quat = np.array(msg.imu_state.quaternion, dtype=np.float32)
            omega = np.array(msg.imu_state.gyroscope, dtype=np.float32)
            gvec = projected_gravity_from_quat_wxyz(quat)
            pitch_deg, tilt_deg = gravity_to_pitch_tilt_deg(gvec)
            vbat = float(getattr(msg, "power_v", float("nan")))

            lx, ly, rx, ry = remote.sticks_snapshot()
            vx_mapped = ly * float(cfg["stick_sign"]["vx"])
            vy_mapped = lx * float(cfg["stick_sign"]["vy"])
            yaw_mapped = rx * float(cfg["stick_sign"]["yaw"])
            btns = remote.active_button_names()

            print("\n" + "=" * 74)
            print(
                f"LowState: {rx_hz:5.1f} Hz | age={age_ms:4.1f} ms | "
                f"Vbat={vbat:5.2f} V | temp=[{min(temps)}, {max(temps)}]°C | max_lost={max(losts)}"
            )
            print(
                f"IMU quat(wxyz)={np.round(quat, 3).tolist()} | "
                f"omega={np.round(omega, 3).tolist()}"
            )
            print(
                f"gvec={np.round(gvec, 3).tolist()} | "
                f"pitch={pitch_deg:+6.1f}° (四足≈0°, 后腿≈-90°, 前腿≈+90°) | "
                f"tilt={tilt_deg:+5.1f}°"
            )
            print("映射后关节角 q (rad) [策略顺序 FL/FR/RL/RR vs default]:")
            for idx, leg in enumerate(LEG_NAMES):
                s = idx * 3
                qv = q[s : s + 3]
                dv = cfg["default_dof_pos"][s : s + 3]
                print(
                    f"  {leg}: q=[{qv[0]:+6.3f}, {qv[1]:+6.3f}, {qv[2]:+6.3f}]  "
                    f"default=[{dv[0]:+5.2f}, {dv[1]:+5.2f}, {dv[2]:+5.2f}]  "
                    f"dq_max={np.max(np.abs(dq[s:s+3])):.2f}"
                )
            print(
                f"遥控器 raw(lx={lx:+.2f}, ly={ly:+.2f}, rx={rx:+.2f}, ry={ry:+.2f}) -> "
                f"映射方向(vx={vx_mapped:+.2f}, vy={vy_mapped:+.2f}, yaw={yaw_mapped:+.2f}) | "
                f"按下={btns} | ESTOP={remote.is_estop_triggered()}"
            )
    except KeyboardInterrupt:
        print("\n[STAGE-0] 已安全退出（全程未发送任何电机指令）。")


if __name__ == "__main__":
    main()
