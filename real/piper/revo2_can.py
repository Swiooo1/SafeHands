"""Revo2 (Basic) dexterous hand driver: classic CAN protocol forwarded by the PiPER arm controller.

Facts (measured 2026-11-08; protocol from agilexrobotics/pyAgxArm):
- The hand is plugged into the aviation connector at the arm end and does not appear on the bus directly; the arm forwards only in **CAN command control mode (0x151 ctrl_mode=1)**.
  In standby mode 0x1Bx commands are swallowed and there is no 0x1Cx feedback at all.
- Control: 0x1B1 position, 0x1B2 speed, 0x1B3 current, 0x1B5 position + time; data[0:2] reserved (data[0] of 0x1B5 = mode),
  data[2:8] = thumb tip, thumb base, index, middle, ring, little; position 0 (open) ~ 100 (closed).
- Feedback: 0x1C0 status (data[0] left/right hand, measured 2; data[2:8] per-finger status) 20 Hz; 0x1C1 position 40 Hz;
  0x1C2 speed 20 Hz (signed); 0x1C3 current 20 Hz (signed).
- After the first 0x1Bx frame is received the feedback is sent periodically.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import can

DEFAULT_CAN = os.environ.get("HB_CAN_FOLLOWER", "can0")   # socketcan interface of the arm that carries the hand (see real/real_config.py)

ID_POS_CTRL = 0x1B1
ID_SPD_CTRL = 0x1B2
ID_CUR_CTRL = 0x1B3
ID_POS_TIME_CTRL = 0x1B5
ID_FB_STATUS = 0x1C0
ID_FB_POS = 0x1C1
ID_FB_SPD = 0x1C2
ID_FB_CUR = 0x1C3
FEEDBACK_IDS = (ID_FB_STATUS, ID_FB_POS, ID_FB_SPD, ID_FB_CUR)
FINGER_NAMES = ("thumb_tip", "thumb_base", "index", "middle", "ring", "pinky")


def _u8(v: float) -> int:
    return max(0, min(100, int(round(v))))


def _s8(b: int) -> int:
    return b - 256 if b > 127 else b


@dataclass
class HandState:
    t: float = 0.0
    left_or_right: int = -1
    status: List[int] = field(default_factory=lambda: [0] * 6)
    pos: List[int] = field(default_factory=lambda: [0] * 6)
    spd: List[int] = field(default_factory=lambda: [0] * 6)
    cur: List[int] = field(default_factory=lambda: [0] * 6)
    hz_pos: float = 0.0


class Revo2Hand:
    """Shares one socketcan bus (can coexist with piper_sdk, each opens its own socket)."""

    def __init__(self, channel: str = DEFAULT_CAN, start_reader: bool = True):
        self.bus = can.Bus(channel=channel, interface="socketcan")
        self.state = HandState()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._pos_times: List[float] = []
        self._th: Optional[threading.Thread] = None
        if start_reader:
            self._th = threading.Thread(target=self._reader, daemon=True)
            self._th.start()

    # ---- send ----
    def set_positions(self, pos: Sequence[float]) -> None:
        """Target positions of the six fingers 0~100 (open -> closed), order thumb_tip, thumb_base, index, middle, ring, pinky."""
        assert len(pos) == 6
        self.bus.send(can.Message(arbitration_id=ID_POS_CTRL,
                                  data=[0, 0] + [_u8(v) for v in pos], is_extended_id=False))

    def set_positions_time(self, pos: Sequence[float], mode: int = 0) -> None:
        assert len(pos) == 6
        self.bus.send(can.Message(arbitration_id=ID_POS_TIME_CTRL,
                                  data=[mode & 0xFF, 0] + [_u8(v) for v in pos], is_extended_id=False))

    def open_all(self) -> None:
        self.set_positions([0] * 6)

    # ---- receive ----
    def _reader(self) -> None:
        while not self._stop.is_set():
            m = self.bus.recv(0.05)
            if m is None or m.arbitration_id not in FEEDBACK_IDS:
                continue
            d = bytes(m.data) + bytes(8)
            with self._lock:
                self.state.t = m.timestamp
                if m.arbitration_id == ID_FB_STATUS:
                    self.state.left_or_right = d[0]
                    self.state.status = list(d[2:8])
                elif m.arbitration_id == ID_FB_POS:
                    self.state.pos = list(d[2:8])
                    self._pos_times.append(m.timestamp)
                    self._pos_times = [t for t in self._pos_times if m.timestamp - t < 1.0]
                    self.state.hz_pos = float(len(self._pos_times))
                elif m.arbitration_id == ID_FB_SPD:
                    self.state.spd = [_s8(b) for b in d[2:8]]
                elif m.arbitration_id == ID_FB_CUR:
                    self.state.cur = [_s8(b) for b in d[2:8]]

    def get_state(self) -> HandState:
        with self._lock:
            return HandState(self.state.t, self.state.left_or_right, list(self.state.status),
                             list(self.state.pos), list(self.state.spd), list(self.state.cur), self.state.hz_pos)

    def alive(self, max_age: float = 0.5) -> bool:
        s = self.get_state()
        return s.t > 0 and (time.time() - s.t) < max_age and s.hz_pos > 0

    def close(self) -> None:
        self._stop.set()
        if self._th:
            self._th.join(0.3)
        self.bus.shutdown()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Revo2 feedback monitor (sends no commands; the arm must be in CAN control mode and the hand must have received one command)")
    ap.add_argument("--can", default=DEFAULT_CAN)
    ap.add_argument("--sec", type=float, default=3.0)
    a = ap.parse_args()
    h = Revo2Hand(a.can)
    t0 = time.time()
    while time.time() - t0 < a.sec:
        time.sleep(0.5)
        s = h.get_state()
        print(f"alive={h.alive()} hz_pos={s.hz_pos:.0f} LR={s.left_or_right} pos={s.pos} cur={s.cur}")
    h.close()
