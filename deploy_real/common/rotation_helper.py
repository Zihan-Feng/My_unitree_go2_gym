"""无万向节死锁姿态与重力投影计算（纯 NumPy，零 scipy 依赖）。

数学上与 sim2sim_go2_stand.py (scipy Rotation.from_quat(xyzw).apply([0,0,-1], inverse=True))
及 IsaacGym quat_rotate_inverse 逐位等价。
"""
import math
import numpy as np


def projected_gravity_from_quat_wxyz(quat_wxyz) -> np.ndarray:
    """将 Unitree LowState / MuJoCo 格式四元数 [w, x, y, z] 转为机体系重力投影 gvec。

    四足水平站立: gvec ≈ [ 0,  0, -1]
    后腿站立(+x朝上): gvec ≈ [-1,  0,  0]  (pitch ≈ -90°)
    前腿倒立(+x朝下): gvec ≈ [+1,  0,  0]  (pitch ≈ +90°)
    """
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-6:
        return np.array([np.nan, np.nan, np.nan], dtype=np.float32)
    w, x, y, z = q / norm

    # R^T @ [0, 0, -1]
    gx = 2.0 * (w * y - x * z)
    gy = -2.0 * (w * x + y * z)
    gz = 2.0 * (x * x + y * y) - 1.0
    return np.array([gx, gy, gz], dtype=np.float32)


def gravity_to_pitch_tilt_deg(gvec) -> tuple:
    """由机体系重力投影 gvec 计算无 -90° 死锁的俯仰角与侧倾角（度）。

    与 eval_go2_stand_disturbance.py 口径完全一致：
      - quad 水平:     pitch ≈   0°, tilt ≈ 0°
      - handstand 后腿: pitch ≈ -90°, tilt ≈ 0°
      - legstand  前腿: pitch ≈ +90°, tilt ≈ 0°
    """
    g = np.asarray(gvec, dtype=np.float64).reshape(3)
    pitch_deg = math.degrees(math.atan2(g[0], -g[2]))
    tilt_deg = math.degrees(math.asin(float(np.clip(g[1], -1.0, 1.0))))
    return pitch_deg, tilt_deg
