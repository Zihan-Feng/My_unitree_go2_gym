"""Unitree Go2 无线遥控器 40 字节协议解析（线程安全 + 边沿锁存）。

字节偏移与 Unitree SDK2 / unitree_rl_gym 实机验证版本严格一致，请勿修改偏移量。
"""
import struct
import threading


class KeyMap:
    R1 = 0
    L1 = 1
    start = 2
    select = 3
    R2 = 4
    L2 = 5
    F1 = 6
    F2 = 7
    A = 8
    B = 9
    X = 10
    Y = 11
    up = 12
    right = 13
    down = 14
    left = 15

    NAMES = {
        0: "R1", 1: "L1", 2: "START", 3: "SELECT",
        4: "R2", 5: "L2", 6: "F1", 7: "F2",
        8: "A", 9: "B", 10: "X", 11: "Y",
        12: "UP", 13: "RIGHT", 14: "DOWN", 15: "LEFT",
    }


class RemoteController:
    def __init__(self):
        self.lx = 0.0
        self.ly = 0.0
        self.rx = 0.0
        self.ry = 0.0
        self.button = [0] * 16
        self._prev_button = [0] * 16
        self._pressed_latch = set()
        self._lock = threading.Lock()

    def set(self, data):
        """解析 LowState.wireless_remote（40 字节 bytes/bytearray/list[int]）。"""
        raw = bytes(data)
        if len(raw) < 24:
            return
        keys = struct.unpack("<H", raw[2:4])[0]
        lx = struct.unpack("<f", raw[4:8])[0]
        rx = struct.unpack("<f", raw[8:12])[0]
        ry = struct.unpack("<f", raw[12:16])[0]
        ly = struct.unpack("<f", raw[20:24])[0]

        with self._lock:
            self._prev_button = self.button[:]
            for i in range(16):
                self.button[i] = (keys >> i) & 1
                if self.button[i] == 1 and self._prev_button[i] == 0:
                    self._pressed_latch.add(i)
            self.lx = lx
            self.rx = rx
            self.ry = ry
            self.ly = ly

    def is_pressed(self, key_idx: int) -> bool:
        """消费一次上升沿锁存事件。"""
        with self._lock:
            if key_idx not in self._pressed_latch:
                return False
            self._pressed_latch.remove(key_idx)
            return True

    def is_down(self, key_idx: int) -> bool:
        """查询当前电平状态（不消费锁存）。"""
        with self._lock:
            return self.button[key_idx] == 1

    def clear_latches(self):
        with self._lock:
            self._pressed_latch.clear()

    def is_estop_triggered(self) -> bool:
        """急停条件：SELECT 单按，或 L2+B 组合按（宇树经典阻尼急停键）。"""
        with self._lock:
            select_hit = (
                self.button[KeyMap.select] == 1
                or KeyMap.select in self._pressed_latch
            )
            l2_b_hit = (
                self.button[KeyMap.L2] == 1 and self.button[KeyMap.B] == 1
            )
            return select_hit or l2_b_hit

    def sticks_snapshot(self):
        with self._lock:
            return self.lx, self.ly, self.rx, self.ry

    def active_button_names(self):
        with self._lock:
            return [
                KeyMap.NAMES[i] for i in range(16) if self.button[i] == 1
            ]
