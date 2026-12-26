"""
PressFit -- custom robosuite press-fit assembly task (the paper's real task: "press the workpiece into the slot").

Reuses the Lift tabletop + UR5e + cube workpiece; adds a **fixed socket** (square slot enclosed by 4 walls) to the arena.
Task: grasp the cube -> move above the slot -> press vertically into the slot -> success when seated (xy inside slot + pressed to the bottom).
Grasping uses the validated cube grasp; alignment uses mink pose IK. Semantically identical to the lightweight press_eval (part pressed into a cavity).
"""
from __future__ import annotations
import numpy as np
from robosuite.environments.manipulation.lift import Lift
from robosuite.utils.mjcf_utils import new_body, new_geom, array_to_string
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.placement_samplers import UniformRandomSampler


class PressFit(Lift):
    def __init__(self, *args, socket_offset=(0.0, 0.16, 0.0),
                 finger_clearance=0.022, wall_h=0.03, wall_th=0.012,
                 elevate=False, pedestal_h=0.04, pedestal_hw=0.008, place_jitter=0.006,
                 **kwargs):
        self._socket_offset = np.array(socket_offset, dtype=float)
        self._fc = finger_clearance          # clearance of the slot inner wall w.r.t. the workpiece (must fit the gripper fingers)
        self._wall_h = wall_h
        self._wall_th = wall_th
        # Elevated workpiece: sits on a narrow pedestal off the table so fingertips can drop into the gaps on both sides and grasp the body (fixes "missed grip")
        self._elevate = elevate
        self._ped_h = pedestal_h             # pedestal height (workpiece raised off the table by this much)
        self._ped_hw = pedestal_hw           # pedestal half-width (< workpiece half-width, leaves fingertip clearance)
        self._place_jitter = place_jitter    # workpiece placement jitter (must be small so it lands on the pedestal)
        super().__init__(*args, **kwargs)

    # Append a fixed socket on top of the Lift model
    def _load_model(self):
        super()._load_model()
        cube_half = 0.022
        inner = cube_half + self._fc                       # slot inner half-width
        th, h = self._wall_th, self._wall_h
        ztop = float(self.table_offset[2])                 # table surface z
        self.socket_pos = np.array(self.table_offset) + self._socket_offset
        self._socket_inner = inner

        body = new_body(name="socket", pos=array_to_string(self.socket_pos))
        wz = h / 2.0                                        # wall center h/2 above the table
        walls = [
            ("socket_wx_p", [th, inner + th, h], [inner + th, 0, wz]),
            ("socket_wx_n", [th, inner + th, h], [-inner - th, 0, wz]),
            ("socket_wy_p", [inner, th, h], [0, inner + th, wz]),
            ("socket_wy_n", [inner, th, h], [0, -inner - th, wz]),
        ]
        for nm, sz, p in walls:
            body.append(new_geom(name=nm, type="box", size=array_to_string(sz),
                                 pos=array_to_string(p), rgba="0.45 0.45 0.5 1",
                                 group=1, friction="1 0.05 0.001"))
        self.model.worldbody.append(body)

        # Elevated workpiece: place a narrow pedestal at the drop point (table center) + constrain placement to the pedestal top
        if self._elevate:
            ped_center = np.array(self.table_offset)
            ped = new_body(name="pedestal", pos=array_to_string(ped_center))
            ped.append(new_geom(name="pedestal_g", type="box",
                                size=array_to_string([self._ped_hw, self._ped_hw, self._ped_h / 2]),
                                pos=array_to_string([0, 0, self._ped_h / 2]),
                                rgba="0.3 0.3 0.35 1", group=1, friction="1 0.05 0.001"))
            self.model.worldbody.append(ped)
            j = self._place_jitter
            self.placement_initializer = UniformRandomSampler(
                name="ObjectSampler", mujoco_objects=self.cube,
                x_range=[-j, j], y_range=[-j, j], rotation=0.0,   # fixed yaw; grasp faces aligned with the pedestal flat edges
                ensure_object_boundary_in_range=False, ensure_valid_placement=False,
                reference_pos=ped_center, z_offset=self._ped_h + 0.005, rng=self.rng)
            # Note: in practice elevation lowered grasp success (33-55% vs 71% on the table) -- workpiece unstable on the narrow pedestal +
            # worse arm IK when raised + fingertip/pedestal interference. So elevate defaults to off; code kept for reference. Prefer a "pre-grasp" to improve grasping.

    def _setup_observables(self):
        observables = super()._setup_observables()
        if self.use_object_obs:
            @sensor(modality="object")
            def socket_pos(obs_cache):
                return np.array(self.socket_pos)
            observables["socket_pos"] = Observable(
                name="socket_pos", sensor=socket_pos, sampling_rate=self.control_freq)
        return observables

    def _check_success(self):
        cube = self.sim.data.body_xpos[self.cube_body_id]
        dxy = float(np.linalg.norm(cube[:2] - self.socket_pos[:2]))
        seated = cube[2] < self.table_offset[2] + 0.04     # pressed down near the table surface (seated)
        return bool(dxy < self._socket_inner and seated)
