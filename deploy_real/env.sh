#!/usr/bin/env bash
# Go2 Edu 板载 Jetson Orin / 直连主机统一部署环境配置
# 用法: source deploy_real/env.sh
# 可通过环境变量覆盖默认配置：
#   GO2_IFACE            连接 Go2 运控板的网卡名（默认 eth0）
#   GO2_CONDA_ENV        若使用 conda 环境，指定环境名（默认空，使用当前 Python）
#   GO2_VENV_DIR         若使用 venv 虚拟环境，指定目录（默认空）
#   CYCLONEDDS_HOME      CycloneDDS 安装目录（自动探测常见路径）
#   GO2_EXTRA_PYTHONPATH 额外需要加入 PYTHONPATH 的路径（如本地源码安装的 unitree_sdk2py）

export GO2_IFACE="${GO2_IFACE:-eth0}"
export GO2_CONDA_ENV="${GO2_CONDA_ENV:-}"
export GO2_VENV_DIR="${GO2_VENV_DIR:-}"

if [ -z "${CYCLONEDDS_HOME:-}" ]; then
    if [ -d "$HOME/cyclonedds_ws/install/cyclonedds" ]; then
        export CYCLONEDDS_HOME="$HOME/cyclonedds_ws/install/cyclonedds"
    else
        export CYCLONEDDS_HOME="$HOME/cyclonedds/install"
    fi
fi

if [ -n "${GO2_CONDA_ENV}" ] && command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)" 2>/dev/null || true
    conda activate "${GO2_CONDA_ENV}" 2>/dev/null \
        || echo "[env] WARN: conda activate ${GO2_CONDA_ENV} 失败，继续使用当前 Python。"
elif [ -n "${GO2_VENV_DIR}" ] && [ -x "${GO2_VENV_DIR}/bin/python3" ]; then
    case ":${PATH}:" in
        *":${GO2_VENV_DIR}/bin:"*) ;;
        *) export PATH="${GO2_VENV_DIR}/bin:${PATH}" ;;
    esac
fi

if [ -n "${GO2_EXTRA_PYTHONPATH:-}" ]; then
    case ":${PYTHONPATH:-}:" in
        *":${GO2_EXTRA_PYTHONPATH}:"*) ;;
        *) export PYTHONPATH="${GO2_EXTRA_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}" ;;
    esac
fi

if [ -d "${CYCLONEDDS_HOME}/lib" ]; then
    case ":${LD_LIBRARY_PATH:-}:" in
        *":${CYCLONEDDS_HOME}/lib:"*) ;;
        *) export LD_LIBRARY_PATH="${CYCLONEDDS_HOME}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
    esac
fi

echo "[env] python=$(which python3)  GO2_IFACE=${GO2_IFACE}  CYCLONEDDS_HOME=${CYCLONEDDS_HOME}"
