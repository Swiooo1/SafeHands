"""Thin wrapper of the PiPER arm (piper_sdk 0.6.2, V2 interface).

Usage:
    arm = PiperArm("can0"); arm.connect()
    arm.ensure_follower()         # 0x470 FC: if the arm was configured as leader (silent), switch it back to follower
    arm.enter_can_ctrl(speed=5)   # 0x151: CAN command control + joint mode; without targets the arm holds in place; this also turns on forwarding to the end-effector (Revo2)
    q = arm.joint_deg()           # feedback angles of the six joints (deg)
    arm.standby()                 # back to standby (also turns the end-effector forwarding off)

Notes:
- In leader (teaching input) mode the arm does not send the 0x2A1~0x2A8 feedback; it only sends 0x155~0x159 command frames while it is being pushed (pitfall found 2026-11-08).
- This wrapper sends no joint targets; motion control is written elsewhere and must pass the safety layer first.
"""
from __future__ import annotations

import os
import time
from typing import List, Optional

from piper_sdk import C_PiperInterface_V2

DEFAULT_CAN = os.environ.get("HB_CAN_FOLLOWER", "can0")   # socketcan interface of the follower arm (see real/real_config.py)


class PiperArm:
    def __init__(self, channel: str = DEFAULT_CAN):
        self.channel = channel
        self.p: Optional[C_PiperInterface_V2] = None

    def connect(self, wait_feedback: float = 1.0) -> bool:
        self.p = C_PiperInterface_V2(self.channel, judge_flag=False)
        self.p.ConnectPort(piper_init=False)
        t0 = time.time()
        while time.time() - t0 < wait_feedback:
            if self.feedback_hz() > 0:
                return True
            time.sleep(0.05)
        return False

    # ---- read ----
    def feedback_hz(self) -> float:
        return float(self.p.GetArmJointMsgs().Hz)

    def joint_deg(self) -> List[float]:
        js = self.p.GetArmJointMsgs().joint_state
        return [getattr(js, f"joint_{i}") / 1000.0 for i in range(1, 7)]

    def leader_cmd_deg(self) -> List[float]:
        """Joint command angles 0x155~0x157 sent by the leader arm (if one is on the bus)."""
        jc = self.p.GetArmJointCtrl().joint_ctrl
        return [getattr(jc, f"joint_{i}") / 1000.0 for i in range(1, 7)]

    def leader_cmd_hz(self) -> float:
        return float(self.p.GetArmJointCtrl().Hz)

    def end_pose(self) -> List[float]:
        e = self.p.GetArmEndPoseMsgs().end_pose
        return [e.X_axis / 1000.0, e.Y_axis / 1000.0, e.Z_axis / 1000.0,
                e.RX_axis / 1000.0, e.RY_axis / 1000.0, e.RZ_axis / 1000.0]  # mm, deg

    def effort(self) -> List[float]:
        hs = self.p.GetArmHighSpdInfoMsgs()
        return [getattr(hs, f"motor_{i}").effort for i in range(1, 7)]

    def status(self):
        return self.p.GetArmStatus().arm_status

    def enabled(self) -> List[bool]:
        return list(self.p.GetArmEnableStatus())

    def motor_faults(self) -> List[str]:
        """Describes the motors that report a fault (FOC status bits of the low-speed feedback 0x261~0x266): stall / driver error / over-current / over-heat / under-voltage / collision. Empty list = normal."""
        ls = self.p.GetArmLowSpdInfoMsgs(); out = []
        for i in range(1, 7):
            f = getattr(ls, f"motor_{i}").foc_status
            bad = [n for n, v in (("stall", f.stall_status), ("driver_err", f.driver_error_status), ("overcurrent", f.driver_overcurrent),
                                  ("overheat", f.motor_overheating or f.driver_overheating), ("low_voltage", f.voltage_too_low), ("collision", f.collision_status)) if v]
            if bad: out.append(f"motor{i}:" + "/".join(bad))
        return out

    def firmware(self) -> str:
        self.p.SearchPiperFirmwareVersion()
        time.sleep(0.3)
        return str(self.p.GetPiperFirmwareVersion())

    # ---- modes ----
    def ensure_follower(self, wait: float = 1.0) -> bool:
        """When the feedback is silent send 0x470 (motion output arm, no offset); returns whether feedback is present."""
        if self.feedback_hz() > 0:
            return True
        self.p.MasterSlaveConfig(0xFC, 0x00, 0x00, 0x00)
        t0 = time.time()
        while time.time() - t0 < wait:
            if self.feedback_hz() > 0:
                return True
            time.sleep(0.05)
        return False

    def enable(self, wait: float = 3.0) -> bool:
        """Enable the six motors (0x471); once enabled the arm holds its current pose. Returns whether all are enabled."""
        t0 = time.time()
        while time.time() - t0 < wait:
            if self.p.EnablePiper():
                return True
            time.sleep(0.05)
        return all(self.enabled())

    def enter_can_ctrl(self, speed: int = 5) -> None:
        """CAN command control + joint mode, speed percentage `speed`; no target is sent, the arm holds in place."""
        self.p.MotionCtrl_2(0x01, 0x01, int(speed), 0x00)

    def standby(self) -> None:
        self.p.MotionCtrl_2(0x00, 0x01, 0, 0x00)

    def close(self) -> None:
        if self.p:
            self.p.DisconnectPort()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="PiPER read-only health check + optional switch to follower / CAN control mode")
    ap.add_argument("--can", default=DEFAULT_CAN)
    ap.add_argument("--follower", action="store_true", help="when the feedback is silent send 0x470 to switch back to follower")
    ap.add_argument("--enable", action="store_true", help="enable the motors (the arm holds its current pose)")
    ap.add_argument("--can-ctrl", action="store_true", help="enter CAN command control mode (no target is sent)")
    ap.add_argument("--standby", action="store_true")
    a = ap.parse_args()
    arm = PiperArm(a.can)
    ok = arm.connect()
    print("feedback:", "OK" if ok else "SILENT (possibly leader mode)", f"{arm.feedback_hz():.0f} Hz")
    if a.follower and not ok:
        print("ensure_follower ->", arm.ensure_follower())
    if a.enable:
        print("enable ->", arm.enable())
    if a.can_ctrl:
        arm.enter_can_ctrl(); time.sleep(0.3)
    if a.standby:
        arm.standby(); time.sleep(0.3)
    s = arm.status()
    print(f"ctrl_mode={s.ctrl_mode} status={s.arm_status} enabled={arm.enabled()} faults={arm.motor_faults() or 'none'}")
    print("joint_deg", [round(x, 1) for x in arm.joint_deg()])
    print("end_pose mm/deg", [round(x, 1) for x in arm.end_pose()])
    print("firmware", arm.firmware())
    arm.close()
