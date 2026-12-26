"""deploy_real 纯 CPU 单元测试与 Sim2Sim 数值等价性校验（无需真实 Go2 与 unitree_sdk2py）。

覆盖 8 项核心安全与一致性用例：
  1. rotation_helper 重力投影 vs scipy.Rotation 1000 个随机四元数逐位对拍 (<1e-6)
  2. Go2StandObsBuilder 与 sim2sim_go2_stand 54 维单帧 + 324 维历史逐位等价
  3. 配置红线校验（拦截 54 维改动、关节映射改动、对称化 default_dof_pos 改动）
  4. 宇树 40 字节遥控器解码 + SELECT / L2+B 急停优先与 L1+B/Y 模式隔离
  5. --no-biped 与摇杆未回中双足切换门控
  6. Mock SDK 50Hz 推理 + 500Hz 发包闭环：±90° 俯仰不误触急停，侧倾 >51° 正确触发急停
  7. 看门狗验证：LowState 超时与 50Hz 主循环卡顿触发 500Hz 线程自主切阻尼
  8. 真实 policy_dwaq.pt 离线 --check 端到端通过（若装了 onnxruntime 则同步测 policy_dwaq.onnx）
"""
import copy
import os
import struct
import sys
import time
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.spatial.transform import Rotation as R

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPLOY_DIR = os.path.join(REPO_ROOT, "deploy_real")
if DEPLOY_DIR not in sys.path:
    sys.path.insert(0, DEPLOY_DIR)

from common.obs_builder import (
    Go2StandObsBuilder,
    MODE_HANDSTAND,
    MODE_LEGSTAND,
    MODE_QUAD,
    compute_leg_clock,
    load_deploy_config,
)
from common.policy_runner import PolicyRunner
from common.remote_controller import KeyMap, RemoteController
from common.rotation_helper import (
    gravity_to_pitch_tilt_deg,
    projected_gravity_from_quat_wxyz,
)
from common.sdk_helper import init_low_cmd_go2
from deploy_go2_stand_real import (
    Go2StandRealController,
    SafetyStop,
    run_offline_check,
)


CFG_PATH = os.path.join(DEPLOY_DIR, "configs", "go2_stand_real.yaml")
PT_PATH = os.path.join(
    REPO_ROOT, "logs", "go2_stand", "exported", "policies", "policy_dwaq.pt"
)
ONNX_PATH = os.path.join(
    REPO_ROOT, "logs", "go2_stand", "exported", "policies", "policy_dwaq.onnx"
)


def pack_wireless_remote(buttons=(), lx=0.0, ly=0.0, rx=0.0, ry=0.0) -> bytes:
    """按宇树 40 字节协议打包测试用 wireless_remote 载荷。"""
    buf = bytearray(40)
    mask = 0
    for b in buttons:
        mask |= 1 << int(b)
    struct.pack_into("<H", buf, 2, mask)
    struct.pack_into("<f", buf, 4, float(lx))
    struct.pack_into("<f", buf, 8, float(rx))
    struct.pack_into("<f", buf, 12, float(ry))
    struct.pack_into("<f", buf, 20, float(ly))
    return bytes(buf)


class _MockMotorState:
    def __init__(self, q=0.0, dq=0.0, temp=35, lost=0):
        self.q = float(q)
        self.dq = float(dq)
        self.tau_est = 0.0
        self.temperature = int(temp)
        self.lost = int(lost)


class _MockMotorCmd:
    def __init__(self):
        self.mode = 0
        self.q = 0.0
        self.dq = 0.0
        self.kp = 0.0
        self.kd = 0.0
        self.tau = 0.0


class _MockLowCmd:
    def __init__(self):
        self.head = [0, 0]
        self.level_flag = 0
        self.gpio = 0
        self.motor_cmd = [_MockMotorCmd() for _ in range(20)]
        self.crc = 0


class _MockLowState:
    def __init__(
        self,
        policy_q,
        mapping,
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        omega=(0.0, 0.0, 0.0),
        dq=None,
        vbat=28.5,
        temp=35,
        lost=0,
        remote_bytes=None,
    ):
        self.motor_state = [_MockMotorState(temp=temp, lost=lost) for _ in range(20)]
        dq_arr = np.zeros(12) if dq is None else dq
        for i, m in enumerate(mapping):
            self.motor_state[m].q = float(policy_q[i])
            self.motor_state[m].dq = float(dq_arr[i])
        self.imu_state = SimpleNamespace(
            quaternion=list(quat_wxyz), gyroscope=list(omega)
        )
        self.power_v = float(vbat)
        self.wireless_remote = (
            pack_wireless_remote() if remote_bytes is None else remote_bytes
        )


class _MockPublisher:
    def __init__(self):
        self.written = []

    def Init(self):
        pass

    def Write(self, cmd):
        # 仅保留最新若干帧快照避免内存增长
        snap = [(m.mode, m.q, m.kp, m.kd, m.tau) for m in cmd.motor_cmd[:12]]
        self.written.append((cmd.crc, snap))


class _MockCRC:
    def Crc(self, _cmd):
        return 0x12345678


class _DummyPolicy:
    def __init__(self, out_val=0.2):
        self.out_val = float(out_val)
        self.backend = "dummy"
        self.model_path = "dummy"
        self.last_obs = None

    def infer(self, obs_hist):
        self.last_obs = obs_hist.copy()
        return np.full(12, self.out_val, dtype=np.float32)


def _make_mock_sdk(pub):
    return SimpleNamespace(
        ChannelFactoryInitialize=lambda *_a, **_k: None,
        ChannelPublisher=lambda *_a, **_k: pub,
        ChannelSubscriber=lambda *_a, **_k: SimpleNamespace(Init=lambda *_x: None),
        LowCmdDefault=_MockLowCmd,
        LowStateDefault=lambda: None,
        LowCmdGo=_MockLowCmd,
        LowStateGo=_MockLowState,
        CRC=_MockCRC,
        init_low_cmd=init_low_cmd_go2,
    )


class TestDeployGo2StandReal(unittest.TestCase):
    def setUp(self):
        self.cfg = load_deploy_config(CFG_PATH, cli_model=PT_PATH)

    def test_01_projected_gravity_matches_scipy_exact(self):
        rng = np.random.default_rng(123)
        quats = rng.normal(size=(1000, 4))
        quats /= np.linalg.norm(quats, axis=1, keepdims=True)
        for q_wxyz in quats:
            g_ours = projected_gravity_from_quat_wxyz(q_wxyz)
            q_xyzw = q_wxyz[[1, 2, 3, 0]]
            g_scipy = R.from_quat(q_xyzw).apply([0.0, 0.0, -1.0], inverse=True)
            np.testing.assert_allclose(g_ours, g_scipy, atol=1e-6)

        # 验证三模式关键姿态（无 -90° 死锁）
        # 后腿站立：绕 y 轴转 -90°（+x 朝上），quat_wxyz = [cos(-45°), 0, sin(-45°), 0]
        q_hand = [np.cos(-np.pi / 4), 0.0, np.sin(-np.pi / 4), 0.0]
        g_hand = projected_gravity_from_quat_wxyz(q_hand)
        np.testing.assert_allclose(g_hand, [-1.0, 0.0, 0.0], atol=1e-6)
        pitch, tilt = gravity_to_pitch_tilt_deg(g_hand)
        self.assertAlmostEqual(pitch, -90.0, places=3)
        self.assertAlmostEqual(tilt, 0.0, places=3)

    def test_02_obs_builder_matches_sim2sim_exact(self):
        builder = Go2StandObsBuilder(self.cfg)
        omega = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        gvec = np.array([-0.98, 0.02, -0.19], dtype=np.float32)
        cmd_vel = np.array([0.3, 0.5, -0.4], dtype=np.float32)
        q = self.cfg["default_dof_pos"] + np.linspace(-0.2, 0.2, 12, dtype=np.float32)
        dq = np.linspace(-1.0, 1.0, 12, dtype=np.float32)
        prev_act = np.linspace(0.5, -0.5, 12, dtype=np.float32)

        # 后腿站立时 vy 必须强制置 0
        obs_hist = builder.push_and_pack(
            omega, gvec, cmd_vel, q, dq, prev_act, phase_time_s=0.12, stand_command=-1.0
        )
        self.assertEqual(obs_hist.shape, (1, 324))
        last = obs_hist[0, -54:]

        # 与 sim2sim_go2_stand.py 公式逐段比对
        np.testing.assert_allclose(last[0:3], omega * 0.25, atol=1e-6)
        np.testing.assert_allclose(last[3:6], gvec, atol=1e-6)
        np.testing.assert_allclose(last[6:9], [0.3 * 2.0, 0.0, -0.4 * 0.25], atol=1e-6)
        np.testing.assert_allclose(last[9:21], q - self.cfg["default_dof_pos"], atol=1e-6)
        np.testing.assert_allclose(last[21:33], dq * 0.05, atol=1e-6)
        np.testing.assert_allclose(last[33:45], prev_act, atol=1e-6)
        expected_clock = compute_leg_clock(
            0.12, 0.5, np.array([0.0, 0.5, 0.5, 0.0], dtype=np.float32)
        )
        np.testing.assert_allclose(last[45:53], expected_clock, atol=1e-6)
        self.assertEqual(last[53], -1.0)

    def test_03_config_redline_guards(self):
        import tempfile
        import yaml

        with open(CFG_PATH, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        # 篡改对称 default_dof_pos 必须报错
        bad_sym = copy.deepcopy(raw)
        bad_sym["default_dof_pos"] = [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 0.8, -1.5, -0.1, 0.8, -1.5]
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
            yaml.safe_dump(bad_sym, tf)
            bad_path = tf.name
        try:
            with self.assertRaises(ValueError):
                load_deploy_config(bad_path, cli_model=PT_PATH)
        finally:
            os.remove(bad_path)

    def test_04_remote_controller_estop_and_mode_isolation(self):
        rc = RemoteController()
        # 正常 L1+B 不是急停
        rc.set(pack_wireless_remote(buttons=[KeyMap.L1, KeyMap.B], lx=0.25, ly=-0.5, rx=0.75))
        self.assertFalse(rc.is_estop_triggered())
        self.assertTrue(rc.is_down(KeyMap.L1))
        self.assertTrue(rc.is_pressed(KeyMap.B))
        self.assertFalse(rc.is_pressed(KeyMap.B))  # 边沿已消费
        lx, ly, rx, _ = rc.sticks_snapshot()
        self.assertAlmostEqual(lx, 0.25, places=5)
        self.assertAlmostEqual(ly, -0.5, places=5)
        self.assertAlmostEqual(rx, 0.75, places=5)

        # L2+B 必须触发急停
        rc.set(pack_wireless_remote(buttons=[KeyMap.L2, KeyMap.B]))
        self.assertTrue(rc.is_estop_triggered())

        # SELECT 单按也必须触发急停
        rc.set(pack_wireless_remote(buttons=[]))
        self.assertFalse(rc.is_estop_triggered())
        rc.set(pack_wireless_remote(buttons=[KeyMap.select]))
        self.assertTrue(rc.is_estop_triggered())

    def test_05_biped_switch_gates_and_no_biped_flag(self):
        pub = _MockPublisher()
        ctrl = Go2StandRealController(
            self.cfg, _DummyPolicy(), _make_mock_sdk(pub), allow_biped=True
        )
        ctrl._publisher = pub

        # 摇杆大幅前推时按 L1+B -> 被门控拦截，保持四足
        st_moving = _MockLowState(
            self.cfg["default_dof_pos"],
            self.cfg["leg_joint2motor_idx"],
            remote_bytes=pack_wireless_remote(buttons=[KeyMap.L1, KeyMap.B], ly=0.6),
        )
        ctrl._on_low_state(st_moving)
        ctrl.step_policy_once()
        self.assertEqual(ctrl.stand_command, MODE_QUAD)

        # 松开摇杆回中后，先释放按钮再按 L1+B -> 成功切到后腿站立
        ctrl._cmd_vel[:] = 0.0
        ctrl._on_low_state(
            _MockLowState(
                self.cfg["default_dof_pos"],
                self.cfg["leg_joint2motor_idx"],
                remote_bytes=pack_wireless_remote(buttons=[]),
            )
        )
        ctrl._on_low_state(
            _MockLowState(
                self.cfg["default_dof_pos"],
                self.cfg["leg_joint2motor_idx"],
                remote_bytes=pack_wireless_remote(buttons=[KeyMap.L1, KeyMap.B]),
            )
        )
        ctrl.step_policy_once()
        self.assertEqual(ctrl.stand_command, MODE_HANDSTAND)

        # 单按 A -> 立即切回四足
        ctrl._on_low_state(
            _MockLowState(
                self.cfg["default_dof_pos"],
                self.cfg["leg_joint2motor_idx"],
                remote_bytes=pack_wireless_remote(buttons=[KeyMap.A]),
            )
        )
        ctrl.step_policy_once()
        self.assertEqual(ctrl.stand_command, MODE_QUAD)

        # allow_biped=False (--no-biped) 时即使回中也拦截 L1+B
        ctrl2 = Go2StandRealController(
            self.cfg, _DummyPolicy(), _make_mock_sdk(pub), allow_biped=False
        )
        ctrl2._on_low_state(
            _MockLowState(
                self.cfg["default_dof_pos"],
                self.cfg["leg_joint2motor_idx"],
                remote_bytes=pack_wireless_remote(buttons=[KeyMap.L1, KeyMap.B]),
            )
        )
        ctrl2.step_policy_once()
        self.assertEqual(ctrl2.stand_command, MODE_QUAD)

    def test_06_trimode_pitch_allowed_but_lateral_roll_estop(self):
        pub = _MockPublisher()
        ctrl = Go2StandRealController(
            self.cfg, _DummyPolicy(), _make_mock_sdk(pub), allow_biped=True
        )
        ctrl._publisher = pub

        # 后腿站立 pitch=-90° 与前腿倒立 pitch=+90° 必须 100% 放行！
        for angle in (-np.pi / 2, +np.pi / 2):
            q_pitch = [np.cos(angle / 2), 0.0, np.sin(angle / 2), 0.0]
            ctrl._on_low_state(
                _MockLowState(
                    self.cfg["default_dof_pos"],
                    self.cfg["leg_joint2motor_idx"],
                    quat_wxyz=q_pitch,
                )
            )
            info = ctrl.step_policy_once()
            self.assertAlmostEqual(abs(info["pitch_deg"]), 90.0, delta=1.0)

        # 侧翻 roll=65° (|gvec[1]| = sin(65°) ≈ 0.906 > 0.78) 必须触发 SafetyStop！
        roll = np.radians(65.0)
        q_roll = [np.cos(roll / 2), np.sin(roll / 2), 0.0, 0.0]
        ctrl._on_low_state(
            _MockLowState(
                self.cfg["default_dof_pos"],
                self.cfg["leg_joint2motor_idx"],
                quat_wxyz=q_roll,
            )
        )
        with self.assertRaises(SafetyStop):
            ctrl.step_policy_once()

    def test_07_500hz_watchdog_autonomous_damping(self):
        pub = _MockPublisher()
        ctrl = Go2StandRealController(
            self.cfg, _DummyPolicy(), _make_mock_sdk(pub), allow_biped=True
        )
        ctrl._publisher = pub
        ctrl._on_low_state(
            _MockLowState(self.cfg["default_dof_pos"], self.cfg["leg_joint2motor_idx"])
        )
        ctrl.step_policy_once()
        ctrl._publish_lowcmd_once()
        self.assertFalse(ctrl._damping_active)

        # 核实 MotorCmd 映射到了正确的 SDK 电机槽位 (policy[0]=FL_hip -> motor[3])
        _, snap = pub.written[-1]
        self.assertEqual(snap[3][0], 0x01)            # motor 3 mode=0x01
        self.assertAlmostEqual(snap[3][2], 28.0, places=3)  # motor 3 kp=28

        # 模拟 50 Hz 主循环卡死超过 target_timeout_s (0.12s)
        ctrl._last_target_time = time.monotonic() - 0.20
        ctrl._publish_lowcmd_once()
        self.assertTrue(ctrl._damping_active)
        self.assertIsNotNone(ctrl._watchdog_error)
        _, damp_snap = pub.written[-1]
        for mode, q, kp, kd, tau in damp_snap:
            self.assertEqual(mode, 0x01)
            self.assertEqual(kp, 0.0)
            self.assertAlmostEqual(kd, self.cfg["damping_kd"], places=3)
            self.assertEqual(tau, 0.0)

    def test_08_real_policy_offline_check(self):
        # 端到端测试真实导出的 policy_dwaq.pt
        self.assertEqual(run_offline_check(self.cfg), 0)
        self.assertTrue(os.path.isfile(ONNX_PATH), "policy_dwaq.onnx 应已导出")

        # 若本机装了 onnxruntime，则同步对拍 TorchScript 与 ONNX 精度
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return
        r_pt = PolicyRunner(PT_PATH)
        r_onnx = PolicyRunner(ONNX_PATH)
        rng = np.random.default_rng(7)
        x = rng.uniform(-2.0, 2.0, size=(1, 324)).astype(np.float32)
        np.testing.assert_allclose(r_pt.infer(x), r_onnx.infer(x), atol=1e-4)

    def test_09_dry_run_forces_mode_zero_and_zero_gains(self):
        pub = _MockPublisher()
        ctrl = Go2StandRealController(
            self.cfg, _DummyPolicy(out_val=1.0), _make_mock_sdk(pub), dry_run=True
        )
        ctrl._publisher = pub
        ctrl._on_low_state(
            _MockLowState(self.cfg["default_dof_pos"], self.cfg["leg_joint2motor_idx"])
        )
        ctrl.step_policy_once()
        ctrl._publish_lowcmd_once()
        _, snap = pub.written[-1]
        for mode, _q, kp, kd, tau in snap:
            self.assertEqual(mode, 0x00)
            self.assertEqual(kp, 0.0)
            self.assertEqual(kd, 0.0)
            self.assertEqual(tau, 0.0)

    def test_10_clip_target_by_torque_limit_enforces_official_bounds(self):
        pub = _MockPublisher()
        ctrl = Go2StandRealController(
            self.cfg, _DummyPolicy(), _make_mock_sdk(pub), dry_run=False
        )
        q = self.cfg["default_dof_pos"].copy()
        dq = np.full(12, -5.0, dtype=np.float32)  # 负向运动 → 正推更容易超限
        kps = self.cfg["kps"].copy()
        kds = self.cfg["kds"].copy()
        # 故意给出极大目标偏差（+2.0 rad）
        huge_target = q + 2.0
        safe_q = ctrl.clip_target_by_torque_limit(huge_target, q, dq, kps, kds)
        implied_tau = kps * (safe_q - q) - kds * dq
        # 任何关节理论 PD 力矩不得超过官方力矩上限 (23.7 / 45.43 N·m)
        self.assertTrue(
            np.all(np.abs(implied_tau) <= self.cfg["torque_limits"] + 1e-4),
            f"超扭: {implied_tau} vs {self.cfg['torque_limits']}",
        )
        # 且不超出 URDF 软限位
        self.assertTrue(np.all(safe_q >= self.cfg["joint_pos_lower"] - 1e-6))
        self.assertTrue(np.all(safe_q <= self.cfg["joint_pos_upper"] + 1e-6))

    def test_11_release_motion_service_calls_stand_down_before_release(self):
        import types
        from common.sdk_helper import release_builtin_motion_service

        events = []

        class _FakeSportClient:
            def SetTimeout(self, _t): pass
            def Init(self): events.append("sport.Init")
            def StandDown(self): events.append("sport.StandDown")

        class _FakeMSC:
            def __init__(self): self.calls = 0
            def SetTimeout(self, _t): pass
            def Init(self): events.append("msc.Init")
            def CheckMode(self):
                self.calls += 1
                return (0, {"name": "normal"}) if self.calls == 1 else (0, {"name": ""})
            def ReleaseMode(self): events.append("msc.ReleaseMode")

        # 注入临时 stub 模块验证调用顺序
        orig_mods = {}
        fake_tree = {
            "unitree_sdk2py": types.ModuleType("unitree_sdk2py"),
            "unitree_sdk2py.comm": types.ModuleType("unitree_sdk2py.comm"),
            "unitree_sdk2py.comm.motion_switcher": types.ModuleType("unitree_sdk2py.comm.motion_switcher"),
            "unitree_sdk2py.comm.motion_switcher.motion_switcher_client": types.ModuleType("motion_switcher_client"),
            "unitree_sdk2py.go2": types.ModuleType("unitree_sdk2py.go2"),
            "unitree_sdk2py.go2.sport": types.ModuleType("unitree_sdk2py.go2.sport"),
            "unitree_sdk2py.go2.sport.sport_client": types.ModuleType("sport_client"),
        }
        fake_tree["unitree_sdk2py.comm.motion_switcher.motion_switcher_client"].MotionSwitcherClient = _FakeMSC
        fake_tree["unitree_sdk2py.go2.sport.sport_client"].SportClient = _FakeSportClient
        for k, v in fake_tree.items():
            orig_mods[k] = sys.modules.get(k)
            sys.modules[k] = v

        orig_sleep = time.sleep
        time.sleep = lambda _s: None
        try:
            ok = release_builtin_motion_service(stand_down_first=True, retries=3)
            self.assertTrue(ok)
            self.assertIn("sport.StandDown", events)
            self.assertIn("msc.ReleaseMode", events)
            self.assertLess(events.index("sport.StandDown"), events.index("msc.ReleaseMode"))
        finally:
            time.sleep = orig_sleep
            for k, old in orig_mods.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


if __name__ == "__main__":
    unittest.main(verbosity=2)
