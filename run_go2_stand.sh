#!/bin/bash
# go2_stand 训练/回放一键脚本（四足 + 倒立(handstand/后腿站立) + legstand(前腿倒立) 一个模型）
# 用法:
#   ./run_go2_stand.sh train   [--num_envs=4096 --max_iterations=50000]
#   ./run_go2_stand.sh export  <run_dir> <checkpoint>   # 导出指定 checkpoint 到 policy_dwaq.pt
#   ./run_go2_stand.sh export_cpu <run_dir> <checkpoint> # 纯 CPU 导出（不抢显卡，可边训练边导出）
#   ./run_go2_stand.sh sim2sim [--flat|--rough --rough-amp 0.025] # MuJoCo 部署验收（WASD前后左右/QE转向/1四足 2前腿倒立 3后腿站立）
#   ./run_go2_stand.sh eval_disturb [args] # 纯 CPU 离线 256 组抗扰定量压测
#   ./run_go2_stand.sh status  # 查看训练/导出状态
set -e
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV="${GO2_CONDA_ENV:-isaacgym}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV}"
# IsaacGym Preview4 在 Ubuntu 22.04/24.04 + Python 3.8 下的动态库路径配置
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export CPLUS_INCLUDE_PATH="${CONDA_PREFIX}/include:${CPLUS_INCLUDE_PATH:-}"
cd "${REPO_DIR}"

case "${1:-train}" in
  train)
    shift
    python legged_gym/scripts/train.py --task=go2_stand --headless "$@"
    ;;
  export)
    shift
    # 用法: ./run_go2_stand.sh export <run_dir> <checkpoint>
    # 例如: ./run_go2_stand.sh export Nov10_12-41-26_ 1000
    RUN_DIR="$1"; CKPT="$2"
    python legged_gym/scripts/play_dreamwaq.py --task=go2_stand --headless --num_envs=32 \
        --load_run="$RUN_DIR" --checkpoint="$CKPT"
    ;;
  export_cpu)
    shift
    # 用法: ./run_go2_stand.sh export_cpu <run_dir> <checkpoint>  （纯 CPU，不抢显卡）
    python export_cpu.py "$1" "$2"
    ;;
  sim2sim)
    shift
    python deploy_mujoco/sim2sim_go2_stand.py "$@"
    ;;
  eval_disturb)
    shift
    python deploy_mujoco/eval_go2_stand_disturbance.py "$@"
    ;;
  status)
    python status.py
    ;;
  *)
    echo "用法: $0 {train|export|export_cpu|sim2sim|eval_disturb|status} [参数...]"
    echo "  sim2sim [--flat|--rough] # MuJoCo 交互验收；--flat 平地；--rough 全屏 24m×24m 粗糙地"
    echo "  eval_disturb [args]    # 纯 CPU 离线 256 组抗扰定量压测"
    exit 1
    ;;
esac
