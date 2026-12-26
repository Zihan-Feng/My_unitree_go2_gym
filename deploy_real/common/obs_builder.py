"""54×6=324 维 DreamWaQ 观测构造器与 YAML 配置加载校验。

严格与 Go2_Stand.py / sim2sim_go2_stand.py 对齐：
  [0:3]   body_ang_vel * 0.25
  [3:6]   projected_gravity (机体系重力投影)
  [6:9]   [vx * 2.0, vy * 2.0, yaw * 0.25] (stand_command != 0 时强制 vy=0)
  [9:21]  (q - default_dof_pos) * 1.0      (顺序 FL, FR, RL, RR)
  [21:33] dq * 0.05                        (顺序 FL, FR, RL, RR)
  [33:45] prev_action                      (clip [-100, 100])
  [45:49] sin(2*pi*leg_phase)              (4 条腿 FL, FR, RL, RR)
  [49:53] cos(2*pi*leg_phase)              (4 条腿 FL, FR, RL, RR)
  [53]    stand_command                    (-1.0 handstand, 0.0 quad, +1.0 legstand)
"""
from collections import deque
import os
import numpy as np
import yaml


MODE_QUAD = 0.0
MODE_HANDSTAND = -1.0
MODE_LEGSTAND = 1.0

MODE_NAMES = {
    -1: "后腿站立(handstand)",
    0: "四足(quad)",
    1: "前腿倒立(legstand)",
}

EXPECTED_LEG_JOINT2MOTOR_IDX = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
EXPECTED_DEFAULT_DOF_POS = np.array(
    [0.1, 0.8, -1.5, -0.1, 1.0, -1.5, 0.1, 0.8, -1.5, -0.1, 1.0, -1.5],
    dtype=np.float32,
)


def resolve_policy_path(cfg: dict, cfg_path: str, cli_model: str = None) -> str:
    """按优先级解析策略文件路径：CLI --model > YAML policy_path > policy_fallback_pt。"""
    candidates = []
    if cli_model:
        candidates.append(cli_model)
    else:
        if cfg.get("policy_path"):
            candidates.append(cfg["policy_path"])
        if cfg.get("policy_fallback_pt"):
            candidates.append(cfg["policy_fallback_pt"])

    cfg_dir = os.path.dirname(os.path.abspath(cfg_path))
    deploy_dir = os.path.dirname(cfg_dir)
    repo_root = os.path.dirname(deploy_dir)

    searched = []
    for raw in candidates:
        if os.path.isabs(raw):
            searched.append(raw)
            if os.path.isfile(raw):
                return raw
            continue
        for base in (os.getcwd(), repo_root, deploy_dir, cfg_dir):
            cand = os.path.abspath(os.path.join(base, raw))
            searched.append(cand)
            if os.path.isfile(cand):
                return cand

    # 额外兜底：检查 deploy_real/models/ 下的同名文件
    for raw in candidates:
        cand = os.path.join(deploy_dir, "models", os.path.basename(raw))
        searched.append(cand)
        if os.path.isfile(cand):
            return cand

    raise FileNotFoundError(
        "未找到策略权重文件，已查找:\n  " + "\n  ".join(dict.fromkeys(searched))
    )


def load_deploy_config(cfg_path: str, cli_model: str = None) -> dict:
    """加载并强校验实机配置，防止误改 54 维红线、映射表或不对称默认站姿。"""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if int(cfg["num_single_obs"]) != 54 or int(cfg["num_obs_hist"]) != 5:
        raise ValueError(
            f"架构红线违背: num_single_obs 必须为 54, num_obs_hist 必须为 5，"
            f"当前为 ({cfg['num_single_obs']}, {cfg['num_obs_hist']})"
        )
    if int(cfg["num_actions"]) != 12:
        raise ValueError(f"num_actions 必须为 12，当前为 {cfg['num_actions']}")

    mapping = list(cfg["leg_joint2motor_idx"])
    if mapping != EXPECTED_LEG_JOINT2MOTOR_IDX:
        raise ValueError(
            f"关节映射表异常: 期望 {EXPECTED_LEG_JOINT2MOTOR_IDX}，当前 {mapping}"
        )

    default_pos = np.asarray(cfg["default_dof_pos"], dtype=np.float32)
    if default_pos.shape != (12,) or not np.allclose(
        default_pos, EXPECTED_DEFAULT_DOF_POS, atol=1e-4
    ):
        raise ValueError(
            "default_dof_pos 必须保持与训练一致的不对称值 "
            "(FL/RL=0.8, FR/RR=1.0)，禁止对称化修改！"
        )

    for key in (
        "kps",
        "kds",
        "startup_kps",
        "startup_kds",
        "low_gain_kps",
        "low_gain_kds",
        "torque_limits",
        "joint_pos_lower",
        "joint_pos_upper",
    ):
        arr = np.asarray(cfg[key], dtype=np.float32)
        if arr.shape != (12,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"配置项 {key} 必须为 12 维有限数值")
        cfg[key] = arr

    if np.any(cfg["joint_pos_lower"] >= cfg["joint_pos_upper"]):
        raise ValueError("joint_pos_lower 必须严格小于 joint_pos_upper")

    cfg["default_dof_pos"] = default_pos
    cfg["gait_offsets"] = np.asarray(cfg["gait_offsets"], dtype=np.float32)
    if cfg["gait_offsets"].shape != (4,):
        raise ValueError("gait_offsets 必须为 4 维 [FL, FR, RL, RR]")

    cfg["cfg_path"] = os.path.abspath(cfg_path)
    cfg["resolved_policy_path"] = resolve_policy_path(cfg, cfg_path, cli_model)
    return cfg


def compute_leg_clock(phase_time_s: float, cycle_time: float, gait_offsets: np.ndarray) -> np.ndarray:
    """与 sim2sim_go2_stand._leg_clock_input 完全一致：前 4 维 sin，后 4 维 cos。"""
    phase = (float(phase_time_s) % float(cycle_time)) / float(cycle_time)
    leg_phase = (phase + gait_offsets) % 1.0
    return np.concatenate(
        [np.sin(2.0 * np.pi * leg_phase), np.cos(2.0 * np.pi * leg_phase)],
        axis=0,
    ).astype(np.float32)


class Go2StandObsBuilder:
    """维护 6 帧 (5 历史 + 1 当前) 54 维观测队列，输出 [1, 324] float32。"""

    def __init__(self, cfg: dict):
        self.num_single_obs = int(cfg["num_single_obs"])
        self.hist_len = int(cfg["num_obs_hist"]) + 1  # 6
        self.total_dim = self.num_single_obs * self.hist_len  # 324

        self.default_dof_pos = np.asarray(cfg["default_dof_pos"], dtype=np.float32)
        self.scale_lin_vel = float(cfg["obs_scales"]["lin_vel"])
        self.scale_ang_vel = float(cfg["obs_scales"]["ang_vel"])
        self.scale_dof_pos = float(cfg["obs_scales"]["dof_pos"])
        self.scale_dof_vel = float(cfg["obs_scales"]["dof_vel"])
        self.clip_obs = float(cfg["clip_observations"])
        self.cycle_time = float(cfg["cycle_time"])
        self.gait_offsets = np.asarray(cfg["gait_offsets"], dtype=np.float32)

        self._hist = deque(maxlen=self.hist_len)
        self.reset_zeros()

    def reset_zeros(self):
        self._hist.clear()
        for _ in range(self.hist_len):
            self._hist.append(np.zeros(self.num_single_obs, dtype=np.float32))

    def build_single_frame(
        self,
        omega: np.ndarray,
        gvec: np.ndarray,
        cmd_vel: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        prev_action: np.ndarray,
        phase_time_s: float,
        stand_command: float,
    ) -> np.ndarray:
        vx = float(cmd_vel[0])
        vy = 0.0 if float(stand_command) != 0.0 else float(cmd_vel[1])
        yaw = float(cmd_vel[2])

        obs = np.zeros(self.num_single_obs, dtype=np.float32)
        obs[0:3] = np.asarray(omega, dtype=np.float32) * self.scale_ang_vel
        obs[3:6] = np.asarray(gvec, dtype=np.float32)
        obs[6] = vx * self.scale_lin_vel
        obs[7] = vy * self.scale_lin_vel
        obs[8] = yaw * self.scale_ang_vel
        obs[9:21] = (np.asarray(q, dtype=np.float32) - self.default_dof_pos) * self.scale_dof_pos
        obs[21:33] = np.asarray(dq, dtype=np.float32) * self.scale_dof_vel
        obs[33:45] = np.asarray(prev_action, dtype=np.float32)
        obs[45:53] = compute_leg_clock(phase_time_s, self.cycle_time, self.gait_offsets)
        obs[53] = float(stand_command)

        return np.clip(obs, -self.clip_obs, self.clip_obs)

    def warmup_fill(
        self,
        omega: np.ndarray,
        gvec: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        stand_command: float = MODE_QUAD,
    ):
        """进入策略前用当前静态真机状态填满 6 帧历史，避免冷启动首拍喂全零抽搐。"""
        frame = self.build_single_frame(
            omega=omega,
            gvec=gvec,
            cmd_vel=np.zeros(3, dtype=np.float32),
            q=q,
            dq=dq,
            prev_action=np.zeros(12, dtype=np.float32),
            phase_time_s=0.0,
            stand_command=stand_command,
        )
        self._hist.clear()
        for _ in range(self.hist_len):
            self._hist.append(frame.copy())

    def push_and_pack(
        self,
        omega: np.ndarray,
        gvec: np.ndarray,
        cmd_vel: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        prev_action: np.ndarray,
        phase_time_s: float,
        stand_command: float,
    ) -> np.ndarray:
        """构造当前 54 维帧、入队并拼成 [1, 324] float32（最旧在前、最新在后）。"""
        frame = self.build_single_frame(
            omega=omega,
            gvec=gvec,
            cmd_vel=cmd_vel,
            q=q,
            dq=dq,
            prev_action=prev_action,
            phase_time_s=phase_time_s,
            stand_command=stand_command,
        )
        self._hist.append(frame)
        return np.concatenate(list(self._hist), axis=0).reshape(1, self.total_dim)
