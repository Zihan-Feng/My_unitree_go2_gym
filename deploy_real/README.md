# Unitree Go2 Edu 三模式站立策略 (`go2_stand`) 实机部署手册

本目录用于将 `My_unitree_go2_gym` 训练的 DreamWaQ 三模式站立策略（**四足 / 后腿站立 / 前腿倒立**，`54×6=324` 维观测）脱线部署至 **Go2 Edu 板载 Jetson Orin**（也兼容 PC 网线直连）。

架构采用**纯 Python `unitree_sdk2py` 单进程双线程**（50 Hz 策略推理 + 500 Hz 独立 `LowCmd` 发包线程与硬件看门狗），支持 **ONNX Runtime (`.onnx`)** 与 **PyTorch TorchScript (`.pt`)** 自动切换，**无需编译 C++ 或 LCM**。

---

## 1. 文件清单

```text
deploy_real/
├── README.md                      # 本手册
├── env.sh                         # Jetson Orin 统一环境变量（网卡/conda/CycloneDDS）
├── launch_tmux.sh                 # 一键 tmux 分屏启动器（dry / hang / quad / real / stop）
├── export_onnx.py                 # 在训练 PC 上将 policy_dwaq.pt 导出为 .onnx
├── check_go2_lowstate.py          # Stage 0：纯只读硬件自检（绝不发指令、不关 sport_mode）
├── deploy_go2_stand_real.py       # 实机主控制器（--check / --dry-run / --low-gain / --no-biped）
├── configs/
│   └── go2_stand_real.yaml        # 与训练严格对齐的参数、扭矩反算上限与安全阈值
└── common/
    ├── obs_builder.py             # 54×6 观测构造、分腿步态时钟与配置红线校验
    ├── policy_runner.py           # ONNX Runtime / TorchScript 统一推理后端
    ├── remote_controller.py       # 宇树 40 字节无线遥控器解析与急停检测
    ├── rotation_helper.py         # 纯 NumPy 四元数重力投影（无 -90° 万向节死锁）
    └── sdk_helper.py              # unitree_sdk2py 延迟加载与 StandDown+ReleaseMode 安全释放
```

---

## 2. 遥控器键位速查（防误触设计）

| 遥控器按键 | 作用 | 说明 |
|---|---|---|
| **`START`** | 武装并启用 RL 策略 | 从 `ARM` 站稳态切入 `POLICY`，初始必为安全**四足模式** |
| **`A`** | 一键切回 **四足模式** (`0`) | 任意策略状态下可随时一键回四足 |
| **`L1 + B`** | 切换 **后腿站立** (`-1`) | 需同时按住 `L1` + 摇杆回中；`--no-biped` 时自动屏蔽 |
| **`L1 + Y`** | 切换 **前腿倒立** (`+1`) | 需同时按住 `L1` + 摇杆回中；`--no-biped` 时自动屏蔽 |
| **左摇杆 上下 / 左右** | 前后速度 `vx` / 左右侧移 `vy` | 双足模式下自动强锁 `vy = 0` |
| **右摇杆 左右** | 偏航角速度 `yaw_rate` | 带死区 `0.08` 与一阶平滑滤波 |
| **`SELECT` 或 `L2 + B`** | **任意时刻一键阻尼急停** | 最高优先级，500 Hz 线程直接切 `kp=0, kd=3.0` 持续 1.5s |
| **终端 `Ctrl-C`** | 终端兜底阻尼急停 | 同样进入 1.5s 阻尼泄力并保存遥测 |

---

## 3. 打包传输至 Go2 板载 Jetson Orin

在训练 PC 上先确认 `policy_dwaq.onnx` 与 `policy_dwaq.pt` 已就绪：

```bash
# （如重新导出了新 checkpoint，可刷新 ONNX）
source ~/miniconda3/etc/profile.d/conda.sh && conda activate isaacgym
python deploy_real/export_onnx.py
```

将 `deploy_real/` 与两个权重打包拷贝到 Jetson Orin（默认 IP `192.168.123.18`，用户名 `unitree`）：

```bash
ssh unitree@192.168.123.18 "mkdir -p ~/go2_stand_deploy/deploy_real/models"
scp -r deploy_real/* unitree@192.168.123.18:~/go2_stand_deploy/deploy_real/
scp logs/go2_stand/exported/policies/policy_dwaq.onnx \
    logs/go2_stand/exported/policies/policy_dwaq.pt \
    unitree@192.168.123.18:~/go2_stand_deploy/deploy_real/models/
```

在 **Jetson Orin** 上安装极简运行依赖（若已装 PyTorch 可直接跑 `.pt`，推荐装 `onnxruntime` 跑 `.onnx`）：

```bash
cd ~/go2_stand_deploy
pip3 install pyyaml numpy onnxruntime
```

查看连接 Go2 运控板的内网网卡名（Jetson Orin 上通常为 `eth0`）：

```bash
ip -br addr   # 找到 192.168.123.x 所在网卡名，下面假设为 eth0
```

---

## 4. 安全分阶段上机 SOP（严禁跳步！）

### Stage 0：离线自检 + 真机硬件级 `--dry-run`（零风险，电机不上电）

1. **离线自检**（不连机器人、不发指令，验证 YAML、ONNX/PT 推理和延迟 `< 3 ms`）：
   ```bash
   source deploy_real/env.sh
   python3 deploy_real/deploy_go2_stand_real.py --check
   ```
   预期输出末尾：`deployment check: OK (no robot connection was opened)`。

2. **纯只读 `LowState` + 硬件级 `DRY-RUN`（推荐直接用 `tmux` 一键分屏启动）**：
   ```bash
   # 上窗格跑主控制器 --dry-run（电机 mode=0x00 不上力、不关 sport_mode）
   # 下窗格跑只读诊断器 check_go2_lowstate.py
   bash deploy_real/launch_tmux.sh dry eth0
   tmux attach -t go2_stand
   ```
   （结束会话：`bash deploy_real/launch_tmux.sh stop`）

   **必须逐项肉眼核验通过后再进入 Stage 2**：
   - `LowState` 刷新率正常（约 `200~500 Hz`），`age < 10 ms`，`Vbat > 26 V`；
   - 四足平放时 `gvec ≈ [0.00, 0.00, -1.00]`，`pitch ≈ 0°`；轻轻抬起狗头，`gvec[0]` 应变**负**（`pitch` 变负）；
   - 映射后的 4 条腿 `FL / FR / RL / RR` 关节角与 `default` 数值接近、符号无反号；
   - 推遥控器左摇杆向前 → `vx > 0`；推左摇杆向左 → `vy > 0`；推右摇杆向左 → `yaw > 0`（若有反号，直接修改 `configs/go2_stand_real.yaml` 中 `stick_sign`）；
   - 按 `START` 后上窗格打印 50 Hz 推理日志、`infer < 5 ms`、`late_policy_steps=0`；按 `SELECT` 或 `L2+B` 立刻触发 `ESTOP` 退出。

---

### Stage 2：吊架悬空联调（强制使用吊架/保护绳）

将 Go2 挂在安全吊架上（四脚离地），**一人专职手持遥控器，手指放在 `SELECT` 或 `L2+B` 上**：

```bash
# 等价于 deploy_go2_stand_real.py eth0 --low-gain --no-biped --no-stand-down
bash deploy_real/launch_tmux.sh hang eth0
tmux attach -t go2_stand
```

> 地面启动（`quad` / `real`）时，控制器会自动先发送 `SportClient.StandDown()` 让狗平稳趴下 1.5s，再调用 `MotionSwitcherClient.ReleaseMode()` 释放内置运控，避免站着断运控砸地；吊架悬空模式 (`hang`) 自动加 `--no-stand-down`。

验证清单：
1. 自动释放 `sport_mode` 后，机器人平稳保持 1s → 2.5s 余弦插值进入默认站姿 → 停在 `ARM` 等待；
2. 按 **`START`** 启动策略，观察四条腿动作柔顺无高频剧烈抖动，终端推理延迟 `< 5 ms`；
3. 按 **`SELECT`** 或 **`L2+B`**，确认电机立刻进入柔和阻尼泄力并退出。

---

### Stage 3：地面四足测试（软垫 + 松弛保护绳，禁用双足）

确认 Stage 2 无异常后，将机器狗放在软垫上，**仍套松弛保护绳**，用正常增益跑四足（含 `StandDown` 安全释放 + 扭矩反算限幅 + 自动录包）：

```bash
bash deploy_real/launch_tmux.sh quad eth0
tmux attach -t go2_stand
```

验证四足站稳、原地慢速前后左右走动、转向以及急停均干净稳定。

---

### Stage 4：地面三模式解锁（后腿站立 / 前腿倒立）

清空周围 2m 障碍物、铺软垫、**保持顶部松弛保护绳**，启动完整三模式：

```bash
bash deploy_real/launch_tmux.sh real eth0
tmux attach -t go2_stand
```

1. 按 **`START`** 先以四足站稳；
2. 确认摇杆回中，按住 **`L1 + B`** 切入 **后腿站立 (`handstand`)**，观察起身与零速保持；
3. 小幅轻推左摇杆测试后腿慢走，随时按 **`A`** 切回四足；
4. 后腿站立完全熟练后再按 **`L1 + Y`** 测试 **前腿倒立 (`legstand`)**。
5. 若出现明显 Sim2Real 偏差，把 `deploy_real/logs/*.npz` 传回分析即可精调。

---

## 5. 常见问题排查

- **收不到 `rt/lowstate`**：检查网卡名是否正确（`ip addr` 确认 `192.168.123.x` 对应网卡），确认防火墙未拦截 DDS 多播/UDP。
- **无法自动释放 `sport_mode`**：先用宇树手机 App 关闭内置运控或切到阻尼态，再加 `--skip-release` 启动。
- **报 `50 Hz 主循环连续超时`**：确认 Jetson 电源模式已切至高性能（`sudo nvpmodel -m 0 && sudo jetson_clocks`），优先使用 `.onnx` 后端。
- **切入双足提示“请松开摇杆回中”**：检查摇杆漂移是否超过 `stick_deadzone: 0.08`，可适当增大死区至 `0.12`。
