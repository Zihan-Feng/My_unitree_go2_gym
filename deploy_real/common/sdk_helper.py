"""Unitree SDK2 Python 延迟加载、LowCmd 初始化与双栈释放内置运控服务。"""
from types import SimpleNamespace
import time

POS_STOP_F = 2.146e9
VEL_STOP_F = 16000.0


def init_low_cmd_go2(cmd, weak_motor=()):
    """按宇树 Go2 官方底层示例初始化 LowCmd 帧头与 12 路 PMSM 伺服模式。"""
    cmd.head[0] = 0xFE
    cmd.head[1] = 0xEF
    cmd.level_flag = 0xFF
    cmd.gpio = 0
    for i in range(len(cmd.motor_cmd)):
        cmd.motor_cmd[i].mode = 0x00 if i in weak_motor else 0x01
        cmd.motor_cmd[i].q = POS_STOP_F
        cmd.motor_cmd[i].dq = VEL_STOP_F
        cmd.motor_cmd[i].kp = 0.0
        cmd.motor_cmd[i].kd = 0.0
        cmd.motor_cmd[i].tau = 0.0


def load_unitree_sdk():
    """延迟导入 unitree_sdk2py，使 --check 与单元测试可在未装 SDK 的机器上运行。"""
    try:
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import (
            unitree_go_msg_dds__LowCmd_,
            unitree_go_msg_dds__LowState_,
        )
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_ as LowCmdGo
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_ as LowStateGo
        from unitree_sdk2py.utils.crc import CRC
    except ImportError as exc:
        raise ImportError(
            "未检测到 unitree_sdk2py。请在目标部署机（Go2 Jetson Orin 或部署 PC）"
            "安装 unitree_sdk2_python 后再连接真机。"
        ) from exc

    return SimpleNamespace(
        ChannelFactoryInitialize=ChannelFactoryInitialize,
        ChannelPublisher=ChannelPublisher,
        ChannelSubscriber=ChannelSubscriber,
        LowCmdDefault=unitree_go_msg_dds__LowCmd_,
        LowStateDefault=unitree_go_msg_dds__LowState_,
        LowCmdGo=LowCmdGo,
        LowStateGo=LowStateGo,
        CRC=CRC,
        init_low_cmd=init_low_cmd_go2,
    )


def release_builtin_motion_service(stand_down_first: bool = True, retries: int = 5):
    """兼容新老 Go2 固件安全释放内置运动服务（参考 quad_deploy/close_sport_client.py）：
    1) 检测到高级运控活跃且 stand_down_first=True 时，先调用 SportClient.StandDown() 让狗平稳趴下，
       防止站立状态直接释放运控导致砸地；
    2) 调用 MotionSwitcherClient.ReleaseMode() 释放内置运动服务；
    3) 若模块缺失或失败，回退到 RobotStateClient.ServiceSwitch('sport_mode', 0)。
    """
    last_err = None
    try:
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
            MotionSwitcherClient,
        )

        sport_client = None
        if stand_down_first:
            try:
                from unitree_sdk2py.go2.sport.sport_client import SportClient

                sport_client = SportClient()
                sport_client.SetTimeout(5.0)
                sport_client.Init()
            except Exception as exc:
                print(f"[SPORT] WARN: SportClient 初始化失败 ({exc})，跳过自动 StandDown。")
                sport_client = None

        msc = MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()
        print("[SPORT] 尝试通过 MotionSwitcherClient 安全释放内置运动服务...")
        for attempt in range(retries):
            code, result = msc.CheckMode()
            active_name = result.get("name", "") if isinstance(result, dict) else ""
            if not active_name:
                print("[SPORT] 内置运动服务已释放（当前无活跃高级模式）。")
                return True
            print(f"[SPORT] 检测到活跃模式 '{active_name}' (code={code})")
            if sport_client is not None and attempt == 0:
                print("[SPORT] 先发送 StandDown() 让机器人平稳趴下 (等待 1.5s)...")
                sport_client.StandDown()
                time.sleep(1.5)
            print("[SPORT] 发送 ReleaseMode()...")
            msc.ReleaseMode()
            time.sleep(1.0)
        last_err = RuntimeError("MotionSwitcherClient 多次 ReleaseMode 后仍未退出高级模式")
    except Exception as exc:
        last_err = exc
        print(f"[SPORT] MotionSwitcherClient 未成功 ({exc})，尝试回退 RobotStateClient...")

    try:
        from unitree_sdk2py.go2.robot_state.robot_state_client import RobotStateClient

        rsc = RobotStateClient()
        rsc.SetTimeout(5.0)
        rsc.Init()
        ret = rsc.ServiceSwitch("sport_mode", 0)
        time.sleep(1.0)
        print(f"[SPORT] 已调用 RobotStateClient.ServiceSwitch('sport_mode', 0), ret={ret}")
        return True
    except Exception as exc:
        raise RuntimeError(
            f"无法自动释放 Go2 内置运动服务。\n"
            f"  MotionSwitcherClient 错误: {last_err}\n"
            f"  RobotStateClient 错误: {exc}\n"
            f"你也可以先在手机 App 手动趴下并关闭运控后，使用 --skip-release 运行。"
        ) from exc
