#!/usr/bin/env bash
# Go2 Edu tmux 一键分屏启动器
# 断 SSH 不掉控，默认进入最安全的 dry 干跑模式（电机 mode=0x00 不上电）。
#
# 用法:
#   bash deploy_real/launch_tmux.sh dry  [eth0]   # 真机硬件级干跑（默认，电机不上力）
#   bash deploy_real/launch_tmux.sh hang [eth0]   # Stage 2：吊架悬空联调（--low-gain --no-biped --no-stand-down）
#   bash deploy_real/launch_tmux.sh quad [eth0]   # Stage 3：地面四足实测（--no-biped + 录包）
#   bash deploy_real/launch_tmux.sh real [eth0]   # Stage 4：完整三模式实测（四足/后腿/前腿 + 录包）
#   bash deploy_real/launch_tmux.sh stop          # 结束 tmux 会话
set -eo pipefail

MODE="${1:-dry}"
IFACE="${2:-${GO2_IFACE:-eth0}}"
SESSION="go2_stand"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ "${MODE}" = "stop" ]; then
    tmux kill-session -t "${SESSION}" 2>/dev/null && echo "[tmux] 已停止会话 ${SESSION}" || echo "[tmux] 会话 ${SESSION} 未运行"
    exit 0
fi

if ! command -v tmux >/dev/null 2>&1; then
    echo "[ERROR] 未安装 tmux，请先运行: sudo apt install -y tmux"
    exit 1
fi

case "${MODE}" in
    dry)
        CTRL_ARGS="${IFACE} --dry-run"
        DESC="真机硬件级 DRY-RUN（电机 mode=0x00 不上电，仅测全链路）"
        ;;
    hang)
        CTRL_ARGS="${IFACE} --low-gain --no-biped --no-stand-down"
        DESC="Stage 2 吊架悬空联调（低增益 kp=20,kd=0.6 + 禁用双足）"
        ;;
    quad)
        CTRL_ARGS="${IFACE} --no-biped --log-dir deploy_real/logs"
        DESC="Stage 3 地面四足实测（正常增益 + 禁用双足 + 录包）"
        ;;
    real)
        CTRL_ARGS="${IFACE} --log-dir deploy_real/logs"
        DESC="Stage 4 完整三模式实测（四足/后腿站立/前腿倒立 + 录包）"
        ;;
    *)
        echo "未知模式: ${MODE}（可选: dry | hang | quad | real | stop）"
        exit 2
        ;;
esac

if tmux has-session -t "${SESSION}" 2>/dev/null; then
    echo "[tmux] 会话 ${SESSION} 已存在，请先运行: bash deploy_real/launch_tmux.sh stop"
    exit 1
fi

CMD_CTRL="cd '${ROOT_DIR}' && source deploy_real/env.sh && python3 deploy_real/deploy_go2_stand_real.py ${CTRL_ARGS}; exec bash"
CMD_MON="cd '${ROOT_DIR}' && source deploy_real/env.sh && python3 deploy_real/check_go2_lowstate.py ${IFACE} --hz 1.0; exec bash"

tmux new-session -d -s "${SESSION}" -n "go2_stand" "${CMD_CTRL}"
tmux split-window -v -t "${SESSION}:0" "${CMD_MON}"
tmux select-pane -t "${SESSION}:0.0"

echo "============================================================"
echo " 启动模式 : ${MODE} -> ${DESC}"
echo " 网卡接口 : ${IFACE}"
echo " 上窗格   : 主控制器 (deploy_go2_stand_real.py)"
echo " 下窗格   : 只读硬件状态监视器 (check_go2_lowstate.py)"
echo " 进入终端 : tmux attach -t ${SESSION}"
echo " 停止会话 : bash deploy_real/launch_tmux.sh stop"
echo "============================================================"
