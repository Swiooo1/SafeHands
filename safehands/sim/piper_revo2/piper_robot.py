"""AgileX PiPER arm robosuite integration (converted from the official Menagerie model, see build_assets.py)."""
import os
import numpy as np

from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.robots import register_robot_class

_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets/piper/robot.xml")


@register_robot_class("FixedBaseRobot")
class Piper(ManipulatorModel):
    """AgileX PiPER 6DoF (reach 62.6cm; with the Revo2 on the wrist the grasp center pointing straight down reaches ~0.585m at base level)."""

    arms = ["right"]

    def __init__(self, idn=0):
        super().__init__(_XML, idn=idn)

    @property
    def default_base(self):
        return "NullMount"   # collision-free base (the RethinkMount pedestal collision body blocks the hand envelope of grasp pose B, 2026-08-21); base height set directly by env base_offset

    @property
    def default_gripper(self):
        return {"right": "Revo2Gripper"}

    @property
    def default_controller_config(self):
        return {"right": "default_panda"}   # fallback only; the env passes the BASIC composite config explicitly

    @property
    def init_qpos(self):
        # grasp-pose-B home (2026-08-21 v4, re-solved for roof 0.52 + pickup (-0.175,-0.21) + platform 0.085):
        # finger-pad frame hovers right above the new pickup point, error 5mm; the old home hovered at the cabinet mouth center and the lateral path under the high wall swept the cabinet
        return np.array([0.066, 1.782, -1.089, 0.202, 0.93, 0.742])   # v9: pickup moved to right in front of the cabinet mouth (-0.21,0) (user's plan), error 3mm; q5=0.93 clears the joint limit

    @property
    def base_xpos_offset(self):
        return {
            "bins": (-0.5, -0.1, 0),
            "empty": (-0.6, 0, 0),
            "table": lambda table_length: (-0.16 - table_length / 2, 0, 0),
        }

    @property
    def top_offset(self):
        return np.array((0, 0, 1.0))

    @property
    def _horizontal_radius(self):
        return 0.4

    @property
    def arm_type(self):
        return "single"
