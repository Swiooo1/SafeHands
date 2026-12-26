"""BrainCo Revo2 Basic dexterous hand robosuite integration (converted from the official brainco-description MJCF, see build_assets.py).

Synergistic-grasp design (keeps the 7-dim action space):
  - External dof=1: scalar >0 closes, <0 opens, integrated (same structure as Robotiq140Gripper).
  - The same normalized target is broadcast to all 11 actuators: each joint's range itself encodes the official mimic coupling
    (four-finger distal 1.63 ~= proximal 1.41x1.155, thumb distal x1), equivalent to the official coupling without equality constraints
    (same approach as robosuite's official Inspire hand; equality constraints lag).
  - Thumb opposition (metacarpal rotation) is held at a fixed preset and does not follow open/close.
"""
import os
import numpy as np

from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.models.grippers import register_gripper

_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets/revo2/gripper.xml")

# Actuator order (matches <actuator> in gripper.xml): [thumb_meta, thumb_prox, thumb_dist,
#   index_prox, index_dist, middle_prox, middle_dist, ring_prox, ring_dist, pinky_prox, pinky_dist]
_N_ACT = 11
_THUMB_META_IDX = 0
# Opposition preset: normalized v -> angle (v+1)/2*1.57; 0.2 -> 0.94rad (FK-measured pinch center (0.055,0.03,0.09), half-closed aperture 3.5cm)
_THUMB_META_PRESET = 0.9   # grasp pose B finalized (2026-08-21): thumb lying sideways against the large face (opposition 1.49rad)


@register_gripper
class Revo2Gripper(GripperModel):
    """BrainCo Revo2 Basic (383g, 50N, 6 motors / 11 joints), 1-DoF synergistic-grasp wrapper."""

    def __init__(self, idn=0):
        super().__init__(_XML, idn=idn)

    def format_action(self, action):
        """Straight-finger inner-pad contact (direction finalized by the user 2026-08-21):
        four-finger distals = position locked near straight (7 deg) -> the whole inner finger pad lies flat on the large face of the workpiece (on the real hand distals are passively coupled, not an active DOF);
        proximals = torque (0.05+0.55g) -> straight fingers rotate about the knuckle to press the face, force does not vanish; thumb rotation = position.
        Actuator order: [meta, th_prox(M), th_dist(M), idx_prox(M), idx_dist(P),
                   mid_prox(M), mid_dist(P), ring_prox(M), ring_dist(P), pk_prox(M), pk_dist(P)]

        Two modes:
          dof=1 (synergistic, for baseline regression): action=[g] broadcast;
          dof=6 (REVO2_DOF=6, 12-dim expert demos, decided by the user 2026-08-22): action = 6 active channels
            [thumb opposition pos, thumb flex, index, middle, ring, pinky], each finger's flexion torque independent -- per-finger commands are truly independent."""
        _cap = float(os.environ.get('GRIP_CAP', '0.65'))
        _slope = float(os.environ.get('GRIP_SLOPE', '0.55'))   # finger torque slope (default unchanged; used by the G0 probe to calibrate against the Revo2 50N spec, 2026-09-27)
        def _flex(g):
            return float(np.clip(0.05 + _slope * float(np.clip(g, -1, 1)), -_cap, _cap))
        out = np.zeros(_N_ACT)
        if len(action) == 6:
            out[_THUMB_META_IDX] = float(np.clip(action[0], -1, 1))
            th = _flex(action[1])
            out[1] = th; out[2] = th                       # both thumb phalanges share one channel (mimic coupling on the real hand)
            out[3] = _flex(action[2]); out[5] = _flex(action[3])
            out[7] = _flex(action[4]); out[9] = _flex(action[5])
        else:
            assert len(action) == 1
            g = float(np.clip(action[0], -1.0, 1.0))
            flex = _flex(g)
            out[_THUMB_META_IDX] = _THUMB_META_PRESET
            out[1] = flex; out[2] = flex          # thumb phalanges torque (wrap-around)
            out[3] = flex; out[5] = flex; out[7] = flex   # index/middle/ring proximal torque
            out[9] = 0.5                          # pinky proximal curled out of the way
        out[4] = -0.85; out[6] = -0.85; out[8] = -0.85  # index/middle/ring distals locked near straight (~7 deg)
        out[10] = -0.85
        self.current_action = out
        return out

    @property
    def init_qpos(self):
        # Fully open + thumb opposition 0.94rad (consistent with the preset, avoids a jump at episode start)
        q = np.zeros(_N_ACT)
        q[_THUMB_META_IDX] = (_THUMB_META_PRESET + 1) / 2 * 1.57
        return q

    @property
    def speed(self):
        return 0.05    # synergistic dexterous-hand closing must be slow (0.2 is a two-finger gripper pace): slow closing lets the wrist dive compensation keep up naturally; sustained +1 = gentle continuous tightening

    @property
    def dof(self):
        return 6 if os.environ.get('REVO2_DOF') == '6' else 1

    @property
    def _important_geoms(self):
        # Grasp check: thumb side vs four-finger side (_check_grasp needs both sides in contact simultaneously)
        thumb = [
            "right_thumb_proximal_link_collision_0",
            "right_thumb_distal_link_collision_0",
            "right_thumb_touch_link_collision_0",
        ]
        fingers = [
            f"right_{f}_{part}_link_collision_0"
            for f in ("index", "middle", "ring", "pinky")
            for part in ("proximal", "distal", "touch")
        ]
        return {
            "left_finger": thumb,
            "right_finger": fingers,
            "left_fingerpad": ["right_thumb_touch_link_collision_0"],
            "right_fingerpad": [
                "right_index_touch_link_collision_0",
                "right_middle_touch_link_collision_0",
            ],
        }
