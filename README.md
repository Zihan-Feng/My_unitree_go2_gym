# Unitree Go2 三模式仿人姿态平衡控制（PPO + DreamWaQ · Sim2Sim · Sim2Real）

基于强化学习（DreamWaQ-PPO）的 **Unitree Go2** 单策略多模态姿态平衡控制项目：使用**单个端到端纯本体感知策略网络**（无视觉/无外部定位），统一实现 **四足行走（`stand_command = 0`）↔ 后腿仿人直立（`stand_command = -1`）↔ 前腿倒立（`stand_command = +1`）** 三种构型的自由切换、后腿零速防漂移定姿、强外力/倾覆力矩抗扰与粗糙微地形适应，并完整打通 **IsaacGym 训练 → MuJoCo Sim2Sim 定量验证 → Unitree Go2 Edu（板载 Jetson Orin）Sim2Real 实机部署**全链路。

> 本项目基于开源框架 [yusongmin1/My_unitree_go2_gym](https://github.com/yusongmin1/My_unitree_go2_gym) 扩展开发，在保留原有算法与任务栈的同时，围绕 `go2_stand` 任务进行了核心算法修复、防漂移与抗扰体系重构、256 组自动化 MuJoCo 评测工具链开发以及完整的板载 Jetson Orin 实机部署实现。

---

## 核心特性与技术亮点

1. **大俯仰无奇异姿态表征与训练稳定性修复**
   - 用**重力投影向量匹配** $\exp(-\|\mathbf{g}_{\text{proj}}-\mathbf{g}^*\|^2/\sigma)$ 替代欧拉角姿态核，彻底消除后腿直立（$-90^\circ$）与前腿倒立（$+84^\circ$）附近的万向节死锁与分支跳变；
   - 引入**左轴水平投影航向角** $\psi = \operatorname{atan2}(-l_x, l_y)$，在非侧翻工作域内对任意大俯仰角连续无翻转；
   - 修复 Critic 回合超时掩码（`time_outs`）引导失真与续训恢复时优化器学习率覆写问题，消除 Critic 价值损失发散。
2. **后腿仿人直立零速防漂移与静力学平衡设计**
   - 结合**零速步态门控**（零指令时强制双后足共支撑）、**窄核静止奖励**（`stand_still_handstand`）与**真实整机质心水平投影对齐**（`com_over_feet_handstand`），在平地标准工况下将 10 s 水平漂移由 `1.334 m` 降至 **`0.185 m`（-86.1%）**，稳态俯仰角对齐至 **`-89.91°`**。
3. **渐进式多维抗扰与微粗糙地形联合微调**
   - 在 IsaacGym 中构建分模式叠加式速度冲量（`±0.75 m/s`）与持续外力/倾覆力矩扰动（双足最高 `±45 N` / `±20 N·m`），并结合渐进抗扰课程与梯度微粗糙地形（`±0.5~2.5 cm` + 20% 纯平地保底）微调；
   - 在 MuJoCo **256 组全量抗扰压测**中，240 组动态推扰/力矩实现 **`100%`（240/240）零摔倒存活**与 **`215/240` 真抗扰保持**（后腿 `-X` 方向外推抗住 `60 N × 0.5 s`）；在粗糙微地形 29 组测试中实现 **`29/29` 全存活**。
4. **纯 Python 单进程双线程 Jetson Orin 实机部署栈（`deploy_real/`）**
   - **50 Hz 策略推理**（ONNX Runtime / TorchScript CPU 自动切换，Orin 实测均值 **`0.71 ms`**，p95 **`1.79 ms`**）+ **500 Hz 独立 `LowCmd` 硬件发包线程**与自主阻尼看门狗；
   - 软件端基于名义 PD 模型的**分关节等效力矩裁剪**（髋/大腿 `23.7 N·m`、小腿 `45.43 N·m`），防止起立瞬态电机过载；
   - 针对真机负载引起的质心前偏，提供平滑生效的**观测俯仰零点校准（`sim2real_trim`）**，在实机上实现四足 ↔ 后腿直立 ↔ 前腿倒立稳定连续切换。

---

## 仓库目录结构

```text
.
├── legged_gym/
│   ├── envs/
│   │   ├── Go2_Stand/                    # 核心任务：三模式仿人直立环境与奖励/抗扰/微粗糙地配置
│   │   │   ├── Go2_Stand.py
│   │   │   └── Go2_Stand_Config.py
│   │   ├── Go2_DreamWaQ/                 # 其他继承任务（DreamWaQ / CTS / AMP / PPO 等）
│   │   └── ...
│   ├── scripts/                          # train.py, play_dreamwaq.py 等训练与导出脚本
│   └── utils/                            # terrain.py（含梯度微粗糙地）、helpers.py、task_registry.py
├── rsl_rl/                               # 强化学习算法库（PPO / DreamWaQ / AMP / CTS）
├── deploy_mujoco/
│   ├── sim2sim_go2_stand.py              # MuJoCo 交互式 Sim2Sim（键盘/手柄 + 实时推扰 + --flat/--rough）
│   ├── eval_go2_stand_disturbance.py     # 纯 CPU 256 组离线抗扰定量压测套件
│   ├── record_go2_stand_video.py         # EGL 离屏高清仿真录屏脚本
│   └── ...
├── deploy_real/                          # Unitree Go2 Edu 板载 Jetson Orin 实机部署栈
│   ├── deploy_go2_stand_real.py          # 50 Hz 推理 + 500 Hz 硬件发包与安全看门狗主控
│   ├── check_go2_lowstate.py             # 纯只读 LowState / IMU / 遥控器诊断工具
│   ├── export_onnx.py                    # TorchScript (.pt) -> ONNX (.onnx) 导出与精度对拍
│   ├── env.sh / launch_tmux.sh           # 板载环境变量与 tmux 分屏安全启动器
│   ├── configs/go2_stand_real.yaml       # 部署配置、分关节扭矩上限、安全阈值与 Sim2Real 零点校准
│   └── common/                           # 观测构造、推理封装、遥控器解析、无奇异重力投影、SDK 封装
├── tests/                                # 单元测试（抗扰环境与实机部署安全逻辑）
├── resources/robots/go2/                 # Go2 URDF / MuJoCo XML / Mesh 模型资产
├── export_cpu.py                         # 纯 CPU 导出 TorchScript 策略（不占 GPU，可边训边导）
├── status.py                             # 零 GPU 占用的 TensorBoard 实时训练进度监控
└── run_go2_stand.sh                      # 训练 / 导出 / Sim2Sim / 压测 / 监控快捷入口脚本
```

---

## 环境配置指南（从零开始）

### 1. 系统与硬件建议
- **训练主机**：Ubuntu 20.04 / 22.04 / 24.04，NVIDIA GPU（建议显存 ≥ 8 GB，如 RTX 3060 / 4060 及以上），已安装 NVIDIA 驱动与 CUDA。
- **部署平台**：Unitree Go2 Edu 板载 Jetson Orin（或 Ubuntu PC 通过网线直连 Go2 运控板 `192.168.123.x`）。

### 2. 创建 Python 3.8 Conda 环境并安装 PyTorch
> IsaacGym Preview 4 官方要求 **Python 3.8**。

```bash
conda create -n isaacgym python=3.8 -y
conda activate isaacgym

# 按本机 CUDA 版本安装 PyTorch（以 CUDA 11.8 为例，也可按需替换为 cu121）
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
```

### 3. 安装 IsaacGym Preview 4
从 [NVIDIA Isaac Gym 官网](https://developer.nvidia.com/isaac-gym) 下载 `IsaacGym_Preview_4_Package.tar.gz` 并解压至 `~/isaacgym`：

```bash
cd ~/isaacgym/python
pip install -e .
```

Ubuntu 22.04 / 24.04 下运行 IsaacGym 如提示找不到 `libpython3.8.so.1.0`，请先导出 Conda 动态库路径（`run_go2_stand.sh` 已自动处理）：

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
```

### 4. 克隆本仓库并安装 `rsl_rl`、`legged_gym` 及仿真依赖

```bash
git clone <你的仓库地址> My_unitree_go2_gym
cd My_unitree_go2_gym

# 1) 安装 rsl_rl 算法库与 legged_gym
pip install -e ./rsl_rl
pip install -e .

# 2) 安装 MuJoCo Sim2Sim、评测、ONNX 导出与实机配置依赖
pip install "numpy<1.24" scipy pyyaml tensorboard mujoco pynput pygame matplotlib onnx onnxruntime pillow
```

> **提示**：
> - `IsaacGym Preview 4` 与 `numpy >= 1.24` 存在 `np.float` 兼容问题，建议锁定 `numpy==1.23.5`。
> - 若需运行本仓库继承的 AMP 系列任务，额外安装 `pip install pybullet`。

### 5. 运行单元测试确认环境正常

```bash
python -m unittest discover -s tests -v
```
全部 17 项测试（抗扰环境逻辑 + 实机观测/看门狗/扭矩裁剪）应显示 `OK`。

---

## 全流程使用指南

完整工作流：**`Train (IsaacGym)` → `Export (PT / ONNX)` → `Sim2Sim (MuJoCo 交互 + 256 组压测)` → `Sim2Real (Go2 Edu)`**

### 第一步：IsaacGym 策略训练

推荐使用 `run_go2_stand.sh`（自动激活 `isaacgym` 环境并设置 `LD_LIBRARY_PATH`）：

```bash
# 从零开始训练三模式策略（默认 4096 并行环境，无头模式）
# 注意：从零训练建议在 Go2_Stand_Config.py 中将 learning_rate 设为 3e-4，
# 或先以 STAND_STAGE='stage1' 预热后腿起立，再切回 'stage2' 放开三模式与行走。
./run_go2_stand.sh train --num_envs=4096 --max_iterations=35000

# 基于已有 checkpoint 续训/分阶段微调（例如：防漂移 -> 平地抗扰 -> 微粗糙地形抗扰）
./run_go2_stand.sh train \
    --resume \
    --load_run=<你的旧训练目录名> \
    --checkpoint=<起始轮次> \
    --run_name=rough_disturb_v1 \
    --max_iterations=5000
```

**推荐分阶段训练路线（与论文四代演进对应）**：
1. **阶段 1（三模式基础策略）**：平地 `mesh_type='plane'`，`learning_rate=3e-4`，学会四足 / 后腿直立 / 前腿倒立基础动作。
2. **阶段 2（零速防漂移微调）**：开启无奇异重力投影、零速步态门控、`stand_still_handstand` 与 `com_over_feet_handstand`，`learning_rate=1e-4`、`entropy_coef=0.001` 微调 ~6,000 轮。
3. **阶段 3（平地强抗扰课程微调）**：开启分模式叠加冲量（`max_push_vel_*`）与持续外力/力矩（`persistent_disturbance=True`）及渐进课程，微调 ~5,000 轮。
4. **阶段 4（微粗糙地形 + 强抗扰联合微调）**：切换 `mesh_type='trimesh'`（`rough_height_range=[0.005, 0.025]`，`rough_flat_prob=0.20`），微调 ~3,500 轮得到最终部署权重。

**实时监控训练进度（零 GPU 占用）**：
```bash
# 终端实时看板（读取最新 TensorBoard 日志）
watch -n 5 ./run_go2_stand.sh status

# 或启动 TensorBoard 网页查看曲线
tensorboard --logdir=logs/go2_stand
```

---

### 第二步：导出部署模型（TorchScript `.pt` 与 ONNX `.onnx`）

1. **纯 CPU 导出 TorchScript（`policy_dwaq.pt`）**——不占用显存，可在训练过程中随时导出验收：
   ```bash
   ./run_go2_stand.sh export_cpu <run_dir> <checkpoint>
   # 示例: ./run_go2_stand.sh export_cpu Dec10_22-30-04_rough_disturb_v1 14500
   ```
   导出文件位于：`logs/go2_stand/exported/policies/policy_dwaq.pt`（输入维度 `1×324`，输出 `1×12`）。

2. **导出 ONNX（`policy_dwaq.onnx`）并自动数值对拍**（用于 Jetson Orin CPU 高速推理）：
   ```bash
   python deploy_real/export_onnx.py \
       --input logs/go2_stand/exported/policies/policy_dwaq.pt \
       --output logs/go2_stand/exported/policies/policy_dwaq.onnx
   ```
   脚本会使用 101 组随机与零输入样本自动校验 PyTorch 与 ONNX Runtime 输出最大误差（要求 `< 1e-4`）。

---

### 第三步：MuJoCo Sim2Sim 验证与定量压测

#### 1. 交互式 MuJoCo 仿真验收（支持实时推扰与地形切换）

```bash
# 开阔平地模式（推荐首测，避开原点障碍物）
./run_go2_stand.sh sim2sim --flat

# 全屏 24m × 24m 连续粗糙微地形模式（默认 ±2.5 cm 起伏）
./run_go2_stand.sh sim2sim --rough --rough-amp 0.025

# 指定其他策略文件并开启实时基座高度曲线窗口
./run_go2_stand.sh sim2sim --flat --plot-height --load_model logs/go2_stand/exported/policies/policy_dwaq.pt
```

**交互按键说明**：
| 按键 | 功能 |
| :--- | :--- |
| `1` / `2` / `3`（或手柄 `A` / `Y` / `B`） | 切换模式：**`1` 四足** / **`2` 前腿倒立** / **`3` 后腿直立** |
| `W` / `S` / `A` / `D` | 前进 / 后退 / 左移 / 右移（双足模式自动锁定侧移为 0） |
| `Q` / `E` | 左转 / 右转偏航角速度 |
| `Space` | 速度指令一键归零 |
| `I` / `K` / `J` / `L` | 施加世界系 `+X / -X / +Y / -Y` 持续外力推扰（可视化红色箭头） |
| `[` / `]` | 降低 / 升高推力档位（`10 / 20 / 30 / 40 / 50 / 60 N`） |
| `;` | 切换持续推扰时长（`0.3 s / 0.5 s`） |
| `U` / `X` | 施加随机水平速度冲量 / 立即清除当前外力 |

#### 2. 纯 CPU 256 组自动化抗扰压测套件

涵盖 **Suite A（瞬时速度冲量 80 组）+ Suite B（持续外力 144 组）+ Suite C（持续倾覆力矩 16 组）+ Suite D（附加负载×低摩擦失配 16 组）**：

```bash
./run_go2_stand.sh eval_disturb \
    --model logs/go2_stand/exported/policies/policy_dwaq.pt \
    --output-json logs/go2_stand/eval_result.json
```

#### 3. 离线高清演示视频录制（可选）

```bash
python deploy_mujoco/record_go2_stand_video.py \
    --load_model logs/go2_stand/exported/policies/policy_dwaq.pt \
    --output videos/go2_stand_demo.mp4 \
    --arrows force
```

---

### 第四步：Unitree Go2 Edu 实机部署（Sim2Real）

> 完整部署细节亦可查阅 [deploy_real/README.md](deploy_real/README.md)。

#### 1. 在 Jetson Orin（或直连主机）配置通信与运行依赖

1. **安装 CycloneDDS（0.10.x）与 `unitree_sdk2_python`**：
   ```bash
   # 编译安装 CycloneDDS（若板载已预装于 ~/cyclonedds/install 可跳过）
   git clone https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x ~/cyclonedds
   cd ~/cyclonedds && mkdir build install && cd build
   cmake .. -DCMAKE_INSTALL_PREFIX=../install && cmake --build . --target install -j$(nproc)

   # 安装 unitree_sdk2_python
   export CYCLONEDDS_HOME="$HOME/cyclonedds/install"
   git clone https://github.com/unitreerobotics/unitree_sdk2_python.git ~/unitree_sdk2_python
   cd ~/unitree_sdk2_python && pip3 install -e .
   ```
2. **安装部署端轻量级 Python 依赖**（推荐 ONNX Runtime，避免板载加载完整 PyTorch）：
   ```bash
   pip3 install numpy pyyaml onnxruntime
   sudo apt install -y tmux
   ```
3. **拷贝部署目录与导出权重至 Jetson Orin**（默认板载 IP `192.168.123.18`）：
   ```bash
   ssh unitree@192.168.123.18 "mkdir -p ~/go2_stand_deploy/deploy_real/models"
   scp -r deploy_real/* unitree@192.168.123.18:~/go2_stand_deploy/deploy_real/
   scp logs/go2_stand/exported/policies/policy_dwaq.onnx \
       logs/go2_stand/exported/policies/policy_dwaq.pt \
       unitree@192.168.123.18:~/go2_stand_deploy/deploy_real/models/
   ```
4. **确认连接 Go2 运控板的内网网卡名**（通常为 `eth0`，IP 段为 `192.168.123.x`）：
   ```bash
   ip -br addr
   ```

#### 2. 严格遵守五阶段安全上机 SOP（严禁跳步）

| 阶段 | 启动命令 | 安全措施与核验目标 |
| :--- | :--- | :--- |
| **Stage 0 离线自检** | `source deploy_real/env.sh && python3 deploy_real/deploy_go2_stand_real.py --check` | 不连接机器人；核验 YAML 配置红线、ONNX 推理输出与 CPU 延迟 `< 3 ms` |
| **Stage 1 真机干跑** | `bash deploy_real/launch_tmux.sh dry eth0` | 电机 `mode=0x00` 不上电、不关内置运控；核验 `LowState` 频率、`gvec` 方向、12 关节符号、摇杆方向与急停触发 |
| **Stage 2 吊架悬空** | `bash deploy_real/launch_tmux.sh hang eth0` | 机器狗悬空吊挂；低增益（`kp=20, kd=0.6`）+ 禁用双足 + 跳过趴下；核验平滑插值起立、按 `START` 后四腿无异常抖动及 `SELECT` 急停 |
| **Stage 3 地面四足** | `bash deploy_real/launch_tmux.sh quad eth0` | 防滑垫 + 松弛保护绳；正常增益 + 禁用双足 + 自动保存 `.npz` 遥测；核验四足站稳、前后左右行走与转向 |
| **Stage 4 三模式解锁** | `bash deploy_real/launch_tmux.sh real eth0` | 清空周围 2 m 障碍物 + 防滑垫 + 松弛保护绳；先四足站稳，再依次测试 `L1+B` 后腿直立与 `L1+Y` 前腿倒立 |

进入/停止 `tmux` 分屏监控会话：
```bash
tmux attach -t go2_stand              # 查看上窗格主控与下窗格只读状态监视器
bash deploy_real/launch_tmux.sh stop  # 结束会话
```

#### 3. 实机遥控器键位说明

| 遥控器按键 | 功能 |
| :--- | :--- |
| `START` | 从 `ARM` 站稳态切入 `POLICY`（默认安全四足模式） |
| `A` | 任意时刻一键切回 **四足模式**（`0`） |
| `L1 + B` | 切入 **后腿仿人直立**（`-1`，需松开摇杆回中） |
| `L1 + Y` | 切入 **前腿倒立**（`+1`，需松开摇杆回中） |
| 左摇杆 / 右摇杆 | `vx`、`vy`（双足自动锁 `0`）/ `yaw_rate` |
| **`SELECT`** 或 **`L2 + B`** 或 **`Ctrl-C`** | **最高优先级一键阻尼急停**（`kp=0, kd=3.0` 持续 1.5 s 柔和泄力） |

#### 4. Sim2Real 俯仰零点校准（应对不同外设负载）

若真机因电池/激光雷达/护架分布导致后腿直立出现轻微前倾或后仰漂移，无需重训策略，直接微调 `deploy_real/configs/go2_stand_real.yaml` 中的 `sim2real_trim` 即可：

```yaml
sim2real_trim:
  handstand_pitch_trim_deg: 3.2   # 正值引导机身微后仰回正（按实机重心位置在 0~4° 间微调）
  legstand_pitch_trim_deg: 0.0
  quad_vx_bias: 0.04
```

---

## 核心实验结果摘要

| 模型阶段 | 平地 10 s 水平漂移 `‖Δxy‖` | 后腿稳态俯仰角 | 双后足共着地率 | 平地 256 组抗扰 (`held/surv`) | 240 组动态抗扰存活率 | 粗糙地 29 组 (`held/surv`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **G1** 初始三模式基线 | `1.334 m` | `-81.04°` | `32.0%` | `219 / 249` | `98.3%` | `24 / 29` |
| **G2** 去死锁 + 防漂移 | **`0.185 m`** | **`-89.91°`** | `60.0%` | `200 / 238` | `93.8%` | `23 / 27` |
| **G3** 平地强抗扰微调 | `0.303 m` | `-85.67°` | `64.0%` | `223 / 252` | **`100.0%`** | `26 / 29` |
| **G4** 粗糙地+抗扰最终部署 | `0.598 m` | `-87.40°` | **`67.0%`** | **`226 / 251`** | **`100.0%`** | **`26 / 29`**（全活） |

- **板载实机性能（Jetson Orin CPU + ONNX Runtime）**：3 轮连续闭环测试累计 `15,037` 步（`300.74 s`），单步推理均值 **`0.71 ms`**（p95 **`1.79 ms`**，相对 `20 ms` 控制周期零超时）；500 Hz 等效力矩反算裁剪将起立瞬态理论峰值力矩可靠约束在硬件安全限值内。

---

## 其他继承任务总览

本仓库同时保留了原框架内的其余 Go2 强化学习任务，可直接按标准流程训练与 Sim2Sim 验证：

| 算法 | Task 名 | 训练命令 | Sim2Sim 脚本 |
| :--- | :--- | :--- | :--- |
| **DreamWaQ** | `go2_stand`（本仓库核心） | `train.py --task=go2_stand --headless` | `deploy_mujoco/sim2sim_go2_stand.py` |
| **DreamWaQ** | `go2_dreamwaq` | `train.py --task=go2_dreamwaq --headless` | `deploy_mujoco/sim2sim_go2_dreamwaq.py` |
| **标准 PPO** | `go2_trot` / `go2_jump` | `train.py --task=go2_trot --headless` | `deploy_mujoco/sim2sim_go2_trot.py` |
| **AMP + DreamWaQ** | `go2_amp_dreamwaq` | `train.py --task=go2_amp_dreamwaq --headless` | `deploy_mujoco/sim2sim_go2_amp_dreamwaq.py` |
| **CTS / AMP+CTS** | `go2_cts` / `go2_amp_cts` | `train.py --task=go2_cts --headless` | `deploy_mujoco/sim2sim_go2_cts.py` |
| **PIE（跑酷）** | `go2_pie` | `train.py --task=go2_pie --headless` | `deploy_mujoco/sim2sim_go2_pie.py` |

---

## 致谢与许可证

本项目采用 [MIT License](./LICENSE) 开源，基于并致谢以下优秀开源项目与研究工作：
- [yusongmin1/My_unitree_go2_gym](https://github.com/yusongmin1/My_unitree_go2_gym) — 基础 Go2 多算法强化学习框架
- [leggedrobotics/legged_gym](https://github.com/leggedrobotics/legged_gym) & `rsl_rl` — ETH Zurich Legged Gym 与 PPO 框架（BSD-3-Clause）
- [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) & `unitree_sdk2_python` — Unitree Go2 资产与 SDK
- [DreamWaQ (arXiv:2301.10602)](https://arxiv.org/abs/2301.10602) — 基于隐式地形想象（CENet）的鲁棒四足运动控制
