"""
Assembly simulation environment factory (robosuite / MuJoCo) -- shared entry point for VLA
fine-tuning demonstrations and world-model data.

Key configuration (validated in afr-vla):
  * Embodiment: UR5e (6 joints) + Robotiq85Gripper (2F-85) -- consistent with world-model action_dim=7;
  * Control: **JOINT_POSITION joint space** (action = 6 joint deltas + 1 gripper = 7).
    The default OSC_POSE is not used: OSC inverts the operational-space mass matrix, random/red-team
    actions easily hit singularities (LinAlgError), and Cartesian actions do not match the joint
    actions we need;
  * Rendering: headless EGL offscreen (MUJOCO_GL=egl), no display available;
  * Task: default NutAssemblySquare (nut onto square peg, contact-rich, closest to bolt assembly); swappable.

Dependency compatibility: the mj_fullM patch is applied at import (see mj_compat).
"""
from __future__ import annotations
import os

os.environ.setdefault("MUJOCO_GL", "egl")          # must be set before importing mujoco
from . import mj_compat
mj_compat.apply()

import robosuite as suite
from robosuite.controllers import load_composite_controller_config
from . import press_fit_env  # noqa: F401  registers the custom PressFit task (registered by class name; import suffices)
from . import cavity_press_env  # noqa: F401  registers CavityPress (physical cavity press-fit)
from . import piper_revo2  # noqa: F401  registers the Piper arm + Revo2Gripper dexterous hand (v2 embodiment)


def make_assembly_env(
    task: str = "NutAssemblySquare",
    robot: str = "UR5e",
    gripper: str = "Robotiq140Gripper",   # 2F-140: grasp 100% (2F-85 only ~71%; long fingers on short pieces often "miss the grip")
    control: str = "JOINT_POSITION",
    cameras=("agentview", "robot0_eye_in_hand"),
    image_hw: int = 128,
    control_freq: int = 20,
    horizon: int = 200,
    use_camera_obs: bool = True,
    **make_kwargs,
):
    """Build the assembly env. Returns a robosuite env (joint controller + offscreen cameras configured)."""
    if os.environ.get('SCENE_V4') == '1':                 # new-scene master switch (2026-10-02, decided by the user): base on the table, cabinet interior 32x26x28cm, wrist D405
        for _k, _v in (('BASE_Z', '0.88'), ('CAV_HD', '0.13'), ('WRIST_CAM', 'd405'), ('THIRD_CAM', 'd405_cab'), ('CAMFX', '1')): os.environ.setdefault(_k, _v)
    if os.environ.get('EMB', '') == 'piper' and robot == "UR5e":   # v2 embodiment master switch (2026-08-20)
        robot, gripper = "Piper", "Revo2Gripper"
    cc = load_composite_controller_config(controller="BASIC", robot=robot)
    for part in ("right", "left"):                  # both arm slots OSC_POSE -> joint control
        if part in cc.get("body_parts", {}):
            arm = cc["body_parts"][part]
            arm["type"] = control
            arm["output_max"] = 0.05               # per-step joint delta cap (rad)
            arm["output_min"] = -0.05
            arm["kp"] = 150                         # tracking stiffness (kp=50 too soft/sluggish; 150 within kp_limits)
    env = suite.make(
        task, robots=robot, gripper_types=gripper, controller_configs=cc,
        has_renderer=False, has_offscreen_renderer=use_camera_obs,
        use_camera_obs=use_camera_obs, camera_names=list(cameras),
        camera_heights=image_hw,
        camera_widths=[(int(round(image_hw * 16 / 9)) if (c == 'robot0_eye_in_hand' and os.environ.get('WRIST_CAM') == 'd405') else (int(round(image_hw * 1.6)) if (c == 'agentview' and os.environ.get('THIRD_CAM') == 'd455') else (int(round(image_hw * 16 / 9)) if (c == 'agentview' and os.environ.get('THIRD_CAM') == 'd405_cab') else image_hw))) for c in cameras],   # D455 color 16:10   # D405: rendered 16:9, rescaled to square on the observation side (2026-10-02)
        control_freq=control_freq, horizon=horizon, **make_kwargs,
    )
    return env
