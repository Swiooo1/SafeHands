"""
CavityPress -- robosuite multi-workpiece sequential assembly (cavity + random slots).

Task (as designed by the user):
  * The cavity starts **empty** and contains N **slots** (N=2..6, random); each slot has a **random position and random color** (6 unambiguous colors);
  * N workpieces sit in a row outside the cavity; each workpiece's color matches one slot;
  * The arm picks the workpieces **one by one** and places each into the **same-colored** slot -> all placed correctly = success;
  * Ordering risk: pieces placed earlier occupy space / block the path; a wrong order collides with already-placed pieces (physical self-collision).

scene_seed determines the whole geometric scene (slot count / slot positions / slot colors / workpiece positions) -> different seed = different scene,
which is used to split train/test sets (disjoint seed ranges). Reuses UR5e + Robotiq140 + JOINT_POSITION.
"""
from __future__ import annotations
import os
import numpy as np
import xml.etree.ElementTree as ET
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject, CompositeObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import new_body, new_geom, array_to_string, CustomMaterial
from robosuite.utils.placement_samplers import UniformRandomSampler, SequentialCompositeSampler
from robosuite.utils.observables import Observable, sensor

# 6 unambiguous type colors (workpiece <-> slot matched one-to-one by color)
# OLDCOLORS=1 (2026-08-08): restore the original palette from before the 08-06 recoloring, for faithful re-evaluation of historical checkpoints
_OC = os.environ.get('OLDCOLORS') == '1'
TYPE_COLORS = (
    # Recoloring (2026-08-06): the original colors were washed out by scene lighting (red rendered as pink 247/131/131); pushed to extreme saturation to compensate;
    #   goal = all three pads clearly separable at 224px (VLA perception floor). Sizes unchanged (decided by the user).
    (0.85, 0.15, 0.15, 1) if _OC else (1.00, 0.02, 0.02, 1),   # red
    (0.15, 0.70, 0.20, 1) if _OC else (0.02, 0.95, 0.05, 1),   # green
    (0.20, 0.40, 0.85, 1) if _OC else (0.05, 0.30, 1.00, 1),   # blue
    (0.90, 0.80, 0.15, 1),   # yellow
    (0.70, 0.25, 0.80, 1),   # purple
    (0.15, 0.75, 0.80, 1),   # cyan
)
MAX_SLOTS = 6



def d405_parts(lens_pos, R):
    """Intel RealSense D405 shape (2026-10-03): 42x42x23mm dark aluminum body, two lenses on the front plate with an 18mm baseline, color stream taken from the left lens.
    Input = left-lens position and camera orientation R (columns: x right, y up, z pointing behind the lens; view direction -z). Returns [(name suffix, type, half-size, center, R, rgba)]"""
    c = lambda v: lens_pos + R @ np.asarray(v, float)
    return [('body', 'box', [0.021, 0.021, 0.0115], c([0.009, 0, 0.0115]), R, '0.13 0.13 0.14 1'),
            ('glass', 'box', [0.0185, 0.0075, 0.0004], c([0.009, 0, -0.0002]), R, '0.03 0.03 0.04 1'),
            ('lensL', 'cylinder', [0.0045, 0.0007], c([0.0, 0, -0.0008]), R, '0.01 0.01 0.02 1'),
            ('lensR', 'cylinder', [0.0045, 0.0007], c([0.018, 0, -0.0008]), R, '0.01 0.01 0.02 1')]

def _mat2quat(R):
    import mujoco as _mj
    q = np.zeros(4); _mj.mju_mat2Quat(q, np.asarray(R, float).flatten()); return q

def _look_R(pos, tgt, up=(0, 0, 1.0)):
    """Camera orientation: view direction pos->tgt, image up aligned as closely as possible with `up`"""
    f = np.asarray(tgt, float) - np.asarray(pos, float); f /= np.linalg.norm(f); up = np.asarray(up, float)
    x = np.cross(f, up)
    if np.linalg.norm(x) < 1e-6: x = np.array([0, 1.0, 0])
    x /= np.linalg.norm(x); y = np.cross(x, f); return np.column_stack([x, y, -f])

def _bar_between(a, b):
    """Long box connecting a->b: returns (center, half-length, R)"""
    a, b = np.asarray(a, float), np.asarray(b, float); v = b - a; L = np.linalg.norm(v); x = v / L
    t = np.array([0, 0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0, 0]); y = np.cross(t, x); y /= np.linalg.norm(y); z = np.cross(x, y)
    return (a + b) / 2, L / 2, np.column_stack([x, y, z])

class CavityPress(ManipulationEnv):
    def __init__(self, robots, *args,
                 cavity_offset=(-0.08, 0.0, 0.0), cavity_half=(0.13, 0.15),  # box: half-depth 0.13 (depth 0.26) / half-width 0.15 (width 0.30, widened); opening faces -X; box close to the base
                 reach_max=0.06,                  # deepest reachable target x (world); after moving the box closer the whole box is reachable
                 wall_h=0.62, wall_th=0.010, enclosed=True,   # closed-top box; top raised to 0.62 (more vertical room for lifting / carrying large pieces; measured 0.65 ~ 97%); opening at -X
                 base_offset=(0.10, 0.0, 0.0),                # base moved +0.10 in X (toward the box): shortens the stretch to the deepest target (0.556->0.456m), removes the deep dead zone; lowering z breaks reaching -> 0%
                 n_slots=None,                    # number of slots; None = random by scene_seed (2..6)
                 scene_seed=0,                    # geometric scene seed (slot count / positions / colors / workpiece positions)
                 slot_shape="circle",             # slot shape: circle (ring wall, more accurate placement) | square (square frame)
                 # -- final dimensions (m) -- workpiece: base radius 17mm / height 44mm; slot: inner radius 24mm (snug, 7mm clearance -> stays upright) / wall height 30mm
                 wp_radius=0.022, wp_height=0.040, slot_inner=0.040, slot_wall_h=0.0,  # slot_inner = floor pad radius (enlarged 0.030->0.040, looser placement check)
                 wp_density=600.0,                # 600 = placement sweet spot (measured placement rate 20%->40%); too heavy is hard to seat / too light bounces away. slot_inner = colored pad radius
                 table_full_size=(0.8, 1.2, 0.05), table_offset=None,   # v2 changes this to (1.0,1.4) inside __init__  # table raised to 0.88: arm reaches horizontally, deep-box success 34%->55% (measured); TABLE_Z env can override (2026-08-08 table-raise experiment)
                 **kwargs):
        # -- v2 embodiment (EMB=piper, 2026-08-20): PiPER+Revo2 scaled cabinet floor (1:2 real switchgear cabinet floor; design draft in
        #    embodiment_piper/ scene redesign v2 draft .md). Base raised 0.10 (table lands in the peak-reach band),
        #    cabinet center -0.035, three rail rows at +-0.065 relative to the cabinet center -> distances from base 0.30/0.365/0.43 (<= 80% reach red line 0.45).
        if os.environ.get('SCENE_V4') == '1':                 # master switch for the new scene (2026-10-02, finalized by the user): base on the table, cabinet interior 32x26x28cm, wrist D405
            for _k, _v in (('BASE_Z', '0.88'), ('CAV_HD', '0.13'), ('WRIST_CAM', 'd405'), ('THIRD_CAM', 'd405_cab'), ('CAMFX', '1')): os.environ.setdefault(_k, _v)
        self._v2 = os.environ.get('EMB', '') == 'piper'
        if self._v2:
            table_full_size = (1.4 if os.environ.get('BASE_Z') else 1.0, 1.4, 0.05)   # larger table (visual margin, 2026-08-22 user instruction); with the base on the table, x extended to 1.4m so the table edge at -0.7 fully supports the base (2026-10-02)
            cavity_offset = (-0.005, 0.0, 0.0)   # deeper cabinet finalized (2026-08-28): cabinet mouth stays at world x=-0.165, extended backward only; pickup position / corridor / grasp calibration all preserved
            cavity_half = (0.16, 0.11)          # interior 32 (X depth) x 22 (Y width) cm (2026-08-28 deepened by 3cm: 15 seeds 45/45; the chronic relay x near failure is cured, 18-24mm all upright)
            base_offset = (0.16, 0.0, float(os.environ.get('BASE_Z', '1.012')))    # BASE_Z=0.88: base directly on the table (2026-10-02, matches the real robot; 13.2cm riser removed); base absolute x=-0.50 (2026-08-22 the user's plan won: the deep row is reached with a -30 deg forward-tilted stretch; the vertical constraint, not arm length, was the real limit)
            reach_max = 0.09    # deep-row world-x limit (after deepening, deep-row radius 0.575; measured reachable with -30 deg forward tilt)
        if os.environ.get('CAV_OFF_X'):
            cavity_offset = (float(os.environ['CAV_OFF_X']), cavity_offset[1], cavity_offset[2])
        self._cav_off = np.array(cavity_offset, float)
        self._cav_hw, self._cav_hd = cavity_half
        # box v2 (2026-08-11, redesigned after the hover-mechanism check): CAV_HW/CAV_HD env vars override half-depth / half-width.
        #   v2 = widened 0.30->0.40 (CAV_HD=0.20), depth/height unchanged -- targets "at the deep slot the wrist view is filled by the dark side-wall band + back wall,
        #   landmarks too sparse -> descent never triggers"; widening moves the side walls out of view while the depth challenge and slot geometry stay the same.
        #   old box (v1) = defaults; full backup in backup_box_v1/BOX_V1.md
        self._cav_hw = float(os.environ.get('CAV_HW', self._cav_hw))
        self._cav_hd = float(os.environ.get('CAV_HD', self._cav_hd))
        if os.environ.get('SCENE_V4') == '1': wall_h = float(os.environ.get('WALL_H_V4', '0.28'))   # new-scene cabinet height 28cm (overrides the 0.52 hard-coded in various scripts)
        self._wall_h, self._wall_th = wall_h, wall_th
        self._wp_r, self._wp_h = wp_radius, wp_height        # workpiece base radius / full height
        # MASS_SCALE (2026-08-08, zero-shot capability-envelope probe): scale workpiece density -> mass by a factor, everything else unchanged
        self._wp_density = wp_density * float(os.environ.get('MASS_SCALE', '1.0'))
        if self._v2:                                             # v2 three-piece set (real cabinet-floor components)
            self.SHAPE_SPEC = dict(self.SHAPE_SPEC_V2)
            self.NAT_COLOR = dict(self.NAT_COLOR_V2)
            self.GRASP_SPEC = dict(self.GRASP_SPEC_V2)
            self._QUEUE_DY = 0.14                                # small pieces, tighter queue spacing
        _scale = float(os.environ.get('WP_SCALE', '1.0'))        # global workpiece size scale (env override); shrinking helps placement stability
        if _scale != 1.0:                                        # instance-level override of SHAPE_SPEC, scaling hx/hy/h/r proportionally
            self.SHAPE_SPEC = {k: {**v, 'h': v['h']*_scale, 'hx': v['hx']*_scale,
                                   'hy': v['hy']*_scale, 'r': v['r']*_scale}
                               for k, v in self.SHAPE_SPEC.items()}
        # PAD_R (2026-08-08, decided by the user): pad radius env override (v3=0.030, 6cm square pad, 2.5cm gap at 8.5cm slot spacing)
        self._slot_inner = float(os.environ.get('PAD_R', slot_inner))    # slot inner radius (snug)
        self._slot_wall_h = slot_wall_h                      # slot wall full height
        self._cube_half = wp_radius                          # compatibility: grasp / sampling use the workpiece radius
        self.table_full_size = table_full_size
        if table_offset is None:
            table_offset = (0, 0, float(os.environ.get('TABLE_Z', '0.88')))   # TABLE_Z: table-raise experiment (2026-08-08)
        self.table_offset = np.array(table_offset, float)
        self.table_friction = (1.0, 5e-3, 1e-4)
        self._scene_seed = scene_seed
        self._reach_max = float(os.environ.get('CAV_REACH', reach_max))   # deepest target world-x limit (hook for the depth-extension experiment, 2026-08-28)
        self._forced_n = n_slots
        self._slot_shape = slot_shape
        self._enclosed = enclosed
        # box v2 (2026-08-11): ENCLOSED=0 = open top (for the low-wall design; 20cm + closed top = the gripper's vertical assembly cannot enter; historically lowering the top -> 0%)
        if os.environ.get('ENCLOSED') is not None:
            self._enclosed = os.environ['ENCLOSED'] == '1'
        elif self._v2:
            self._enclosed = True                # v2 closed top (2026-08-21, decided by the user: mimics a real switchgear cabinet, only the front is open;
                                                 #  top height set by the closed-top reachability probe; remember the oft50 lesson where the closed top boxed in the expert)
        self._base_offset = base_offset
        self._sample_scene(scene_seed)           # determine n / slot positions / slot color types
        super().__init__(robots, *args, **kwargs)

    # ---- scene sampling (seed determines the whole geometry) ----
    def _reachable_xy(self, xr, yr):
        """Whether pad position (xr,yr) relative to the box center lies in the region the arm can reach with a vertical descent (measured reachmap, base0 / table 0.88).
        Dead zone = deep (large x) and to the left (-Y) -- the UR5e workspace is left/right asymmetric."""
        if self._v2:                     # PiPER dead-zone map not measured; verified separately by the reach-margin probe
            return True
        if xr > 0.02 and yr < -0.02:     # deep + (-Y) main dead zone (tightened: boundary point yr~-0.04 also fails to place; excluding it -> 6 seeds 100%)
            return False
        if xr > 0.10 and yr > 0.12:      # deepest far +Y corner
            return False
        if xr > 0.0 and yr < -0.12:      # far -Y edge
            return False
        return True

    def _sample_scene(self, seed):
        rng = np.random.default_rng(seed)
        n = self._forced_n or 6                                # default 6 workpieces
        # floor markers: **a single column along the box depth (X) direction**, Y~0, evenly spaced (placed pieces do not touch each other)
        hw, hd = self._cav_hw, self._cav_hd
        margin = 0.030                                         # column-to-wall margin (fixed, decoupled from pad radius)
        spacing = float(os.environ.get('SLOT_SPACING', '0.080')) if self._v2 else 0.085   # v2 = 1:2 scaled real rail-row pitch 130mm (SLOT_SPACING hook: depth-extension experiment)
        part_r = 0.042                                         # workpiece footprint radius
        x_hi = min(hw - (part_r + 0.012), self._reach_max - self._cav_off[0])   # deepest target: piece must not hit the back wall (12mm margin)
        x_lo = -hw + margin
        span = (n - 1) * spacing
        # center the column; if it exceeds the reachable span, compress the spacing
        if span > (x_hi - x_lo) and n > 1:
            spacing = (x_hi - x_lo) / (n - 1); span = x_hi - x_lo
        _shift = float(os.environ.get('SLOT_SHIFT', '0'))   # row offset back to 0 (2026-08-27, decided by the user: +20mm was clipped to +10mm by the env reach limit; large-sample check showed no improvement on near; the siting conclusion is void)
        x_center = float(np.clip(0.0 + _shift, x_lo + span / 2, x_hi - span / 2))
        _nshift = float(os.environ.get('NEAR_SHIFT', '0'))   # near row alone moved 10mm deeper, finalized (2026-08-27: 8 seeds 24/24 vs baseline 21/24; runway 65->75mm + arm pose clears the door frame; near-mid 55mm neighbor distance = 7mm piece gap is feasible; 20mm would hit the piece; moving near+mid together was worse at 10/12)
        pts = []
        for k in range(n):
            x = x_center + (k - (n - 1) / 2.0) * spacing
            if k == 0: x += _nshift
            if k == 1: x += float(os.environ.get('MID_SHIFT', '0'))   # mid-row offset alone (2026-08-27 user plan: move near+mid together, keep 65mm neighbor distance, shift the compression to mid-far)
            # PAD_ALIGN (2026-08-08, decided by the user): remove the Y jitter, three targets in a straight column along X (depthwise layout unchanged)
            y = 0.0 if os.environ.get('PAD_ALIGN') == '1' else float(rng.uniform(-0.008, 0.008))
            pts.append(np.array([x, y]))
        self._slots = pts
        self._n = len(self._slots)
        # colors: n distinct colors; marker k has the same color as workpiece k -> color-matching task
        self._slot_types = list(rng.permutation(len(TYPE_COLORS))[:self._n])
        # types (tall/medium/low): all 3 guaranteed present, count of each random
        shapes = [0, 1, 2] + [int(rng.integers(0, 3)) for _ in range(self._n - 3)]
        rng.shuffle(shapes)
        self._wp_shapes = shapes[:self._n]
        self._scene_rng = rng

    # ---- model ----
    def _load_model(self):
        super()._load_model()
        xpos = np.array(self.robots[0].robot_model.base_xpos_offset["table"](1.0 if (self._v2 and os.environ.get('BASE_Z')) else self.table_full_size[0]), float)   # with the base on the table the table is longer, but the base is still positioned as for a 1.0m table (world x=-0.5 unchanged)
        xpos = xpos + np.array(self._base_offset)        # adjust the arm base (raise / shift fore-aft) to clear the high walls when reaching into the closed box
        self.robots[0].robot_model.set_base_xpos(xpos)
        if os.environ.get('WRIST_CAM') == 'd405':                   # D405 body 42 (W) x 23 (T) x 42 (H) mm, attached to the flange; pose set in _aim_wrist_cam according to the camera
            import xml.etree.ElementTree as _ET
            for b_ in self.robots[0].robot_model.worldbody.iter('body'):
                if b_.get('name', '').endswith('right_hand'):
                    b_.append(_ET.Element('geom', attrib={'name': 'robot0_d405_col', 'type': 'box', 'size': '0.021 0.021 0.0115', 'pos': '0 0 0',
                                                         'rgba': '0.13 0.13 0.14 1', 'group': '1', 'contype': '1', 'conaffinity': '1', 'mass': '0.06'}))
                    for nm_, ty_, sz_, rg_ in (('glass', 'box', '0.0185 0.0075 0.0004', '0.03 0.03 0.04 1'), ('lensL', 'cylinder', '0.0045 0.0007', '0.01 0.01 0.02 1'),
                                               ('lensR', 'cylinder', '0.0045 0.0007', '0.01 0.01 0.02 1'), ('ring', 'cylinder', '0.036 0.002', '0.20 0.20 0.22 1')):
                        b_.append(_ET.Element('geom', attrib={'name': f'robot0_d405_{nm_}', 'type': ty_, 'size': sz_, 'pos': '0 0 0', 'rgba': rg_, 'group': '1', 'contype': '0', 'conaffinity': '0', 'mass': '0.001'}))
                    b_.append(_ET.Element('geom', attrib={'name': 'robot0_d405_arm', 'type': 'box', 'size': '0.03 0.009 0.003', 'pos': '0 0 0',   # printed bracket arm (flange ring -> camera back)
                                                         'rgba': '0.22 0.22 0.24 1', 'group': '1', 'contype': '1', 'conaffinity': '1', 'mass': '0.02'}))
                    break
        self._base_x = float(xpos[0])                    # record base x (the horizontal camera follows it)
        arena = TableArena(table_full_size=self.table_full_size,
                           table_friction=self.table_friction, table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])

        # N workpieces (each matching one slot color) in a row outside the cavity -- three real component looks (capacitor / relay / transistor), matching the geometric scene
        self.cubes = []
        for i in range(self._n):
            c = TYPE_COLORS[self._wp_shapes[i]]   # color by type (3 workpiece types = 3 colors)
            self.cubes.append(self._make_workpiece(f"cube{i}", list(c), self._wp_shapes[i]))
        self.cavity_pos = self.table_offset + self._cav_off
        cav = self._make_cavity()

        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[r.robot_model for r in self.robots],
            mujoco_objects=self.cubes)
        self.model.merge_assets(self.cubes[0])  # ensure assets
        self.model.worldbody.append(cav)
        self._add_cameras(cav, float(self.table_offset[2]))
        self._add_conveyor()
        self._make_placement()

    # pickup position (relative to box center): in front of the open face, visible to the base camera
    @property
    def _pickup_xy(self):
        if self._v2:
            # v2: pickup position (-0.175,-0.21) -> r=0.31 (r=0.225 straight ahead is in the inner dead zone; at -0.16 the thumb envelope of grasp pose B
            # hits the cabinet side-wall corner, so moved 5cm further out, 2026-08-21)
            return np.array([-(self._cav_hw + 0.045), 0.0])    # straight in front of the cabinet mouth (2026-08-22 user plan: shortest carry cures carry tilt); facing the opening with no side wall, r=0.29 green band; old y=-0.30 (wall clearance) superseded
        return np.array([-(self._cav_hw + 0.05), 0.0])         # pickup position close to the open face so basecam sees the workpiece shape clearly

    _QUEUE_DY = 0.18                                          # queue spacing along -Y (enlarged after pieces grew to 6cm, so the open gripper does not touch the next piece)

    # v2 conveyor raised platform: low-piece grasp height lifted from z0.90 into the servo sweet zone 0.94 (z<0.92 inner-boundary residual 10mm+, 2026-08-20 probe)
    @property
    def _belt_top(self):
        return 0.037 if self._v2 else 0.002   # v2 grasp sweet-spot height (base-pedestal collision removed along with NullMount)

    def _add_conveyor(self):
        # conveyor: horizontal, along Y (parallel to the box's wide face), at the pickup position outside the opening, extending to the -Y queue area
        px, py = self._pickup_xy
        cx = self.cavity_pos[0] + px; cy0 = self.cavity_pos[1] + py
        ylen = (self._n) * self._QUEUE_DY / 2.0 + 0.08
        bh = 0.012 if not self._v2 else (self._belt_top + 0.010) / 2   # v2: raised platform (thicker belt body)
        kw = {} if self._v2 else dict(contype="0", conaffinity="0")    # v2 platform must be solid (pieces sit on the belt); v1 visual only (pieces sit on the table)
        bhx, bcx = 0.045, cx
        if os.environ.get('SCENE_V4') == '1': bhx, bcx = 0.040, cx - 0.005      # new scene: the belt edge on the cabinet side pulled in by 1cm, flush with the cabinet front face (x=-0.175), no longer poking into the side wall (2026-10-03)
        belt = new_geom(name="conveyor", type="box",
                        size=array_to_string([bhx, ylen, bh]),   # belt width narrowed 0.12->0.09 (still fits 6cm pieces)
                        pos=array_to_string([bcx, cy0 - ylen + 0.10, self.table_offset[2] + self._belt_top - bh]),
                        rgba="0.18 0.18 0.20 1", group=1, friction="1 0.05 0.001", **kw)
        self.model.worldbody.append(belt)

    # three workpiece specs (tall/medium/low, UR5e real scale 6~12cm). h = full height, dz = grasp-point z offset from the geometric center, r = footprint radius.
    # theme: machined metal parts. Center of mass kept low via "wide base geometry + high density" -> easy to grasp, does not tip.
    # three rectangular blocks, **uniform ~6cm cross-section (enlarged for easier gripping, ~3cm lateral tolerance)**, distinguished only by height. hx/hy = base half-widths, h = full height, r = footprint radius
    SHAPE_SPEC = {
        0: dict(name="flat module", h=0.045, dz=0.000, hx=0.030, hy=0.030, r=0.042),  # low: 6x6x4.5cm (raised to guarantee a vertical gripping segment)
        1: dict(name="junction box", h=0.070, dz=0.000, hx=0.030, hy=0.030, r=0.042),  # medium: 6x6x7cm
        2: dict(name="relay", h=0.100, dz=0.000, hx=0.030, hy=0.030, r=0.042),  # tall: 6x6x10cm
    }

    # workpiece **natural material colors** (no red/green/blue; distinguished by shape, targets use pads)
    NAT_COLOR = {
        0: [0.66, 0.68, 0.71, 1.0],   # flat module: aluminum (heat sink)
        1: [0.28, 0.30, 0.34, 1.0],   # junction box: graphite dark gray
        2: [0.72, 0.66, 0.50, 1.0],   # relay: beige (common for terminal blocks)
    }

    # -- v2 three-piece set (EMB=piper, 2026-08-20): real cabinet-floor DIN-rail components, real sizes not scaled --
    # maximize silhouette differences (lesson from the word-swap probe: visual shape is the fallback when language is weak); widths (Y) 2.8~6cm all within the Revo2 pinch aperture
    # width constraint (2026-08-20 measured gear table): the wider the Revo2 opens, the lower the fingertips droop (pre0: aperture 7.9 / droop 5.6cm -> pre5: 3.2/0.6),
    # piece width > 4cm needs a wide opening -> fingertips would poke the conveyor platform; hence all three widths (Y) are limited to <= 3.6cm (terminal block uses a narrow-tall form, realistic)
    SHAPE_SPEC_V2 = {
        0: dict(name="contactor", h=0.075, dz=0.000, hx=0.024, hy=0.018, r=0.030),  # contactor 3.6 wide x 4.8 deep x 7.5 tall (2026-08-24 type change: the old 5-tall terminal block grasped at the upper 1/3 always dropped during carry; a tall piece puts the pinch line near the center of mass; TERM_SHAPE="hx,hy,h" can override)
        1: dict(name="breaker",   h=0.055, dz=0.000, hx=0.035, hy=0.018, r=0.039),  # medium: 3.6 wide x 7 deep x 5.5 tall
        2: dict(name="relay",   h=0.065, dz=0.000, hx=0.0275, hy=0.014, r=0.031), # tall: 2.8 wide x 5.5 deep x 6.5 tall
    }
    if os.environ.get('RELAY_SHAPE'):
        _rx, _ry, _rh = [float(v) for v in os.environ['RELAY_SHAPE'].split(',')]
        SHAPE_SPEC_V2[2] = dict(name="relay", h=_rh, dz=0.000, hx=_rx, hy=_ry,
                                r=float(np.hypot(_rx, _ry)))
    if os.environ.get('TERM_SHAPE'):
        _tx, _ty, _th = [float(v) for v in os.environ['TERM_SHAPE'].split(',')]
        SHAPE_SPEC_V2[0] = dict(name="terminal block", h=_th, dz=0.000, hx=_tx, hy=_ty,
                                r=float(np.hypot(_tx, _ty)))
    NAT_COLOR_V2 = {
        0: [0.28, 0.30, 0.33, 1.0],   # contactor: dark gray housing (realistic color; three-way split with the off-white breaker / light-blue relay)
        1: [0.90, 0.90, 0.87, 1.0],   # breaker: off-white
        2: [0.55, 0.62, 0.74, 1.0],   # relay: light-blue housing
    }
    # gz set by pinch geometry (2026-08-20): the Revo2 pinch has a z split (thumb ~2.9cm higher than the four fingers); the thumb must land on the upper
    # half of the side face, not on the top edge (top edge = pushes it over); the four fingers land on the lower half without reaching below the piece bottom
    # gz and the pre-close gear jointly satisfy: fingertip droop < grasp height - platform surface (belt-poke budget), aperture > piece width + 1cm
    GRASP_SPEC_V2 = {
        0: dict(gz=0.15, open=-1.0, close=1.0, hold=100),   # terminal block: pinch upper half (droop budget 3.2cm @pre3)
        1: dict(gz=0.10, open=-1.0, close=1.0, hold=100),   # breaker: pinch upper-middle (budget 3.3cm @pre3)
        2: dict(gz=-0.08, open=-1.0, close=1.0, hold=110),  # relay: pinch low (pre4, droop 1.7, budget 2.75)
    }

    def _make_workpiece(self, name, rgba, shape):
        if self._v2:
            return self._make_workpiece_v2(name, shape)
        # three **rectangular-block** electrical components with details (fins / panel / screws / terminals / label), realistic rather than abstract
        sp = self.SHAPE_SPEC[shape]
        hx, hy, H = sp["hx"], sp["hy"], sp["h"] / 2.0
        col = list(self.NAT_COLOR[shape])
        sil = [0.82, 0.82, 0.85, 1.0]; blk = [0.10, 0.10, 0.12, 1.0]; wht = [0.90, 0.90, 0.92, 1.0]
        dark = [col[0] * 0.5, col[1] * 0.5, col[2] * 0.55, 1.0]
        T, S, L, C = [], [], [], []
        def add(t, s, l, c): T.append(t); S.append(s); L.append(l); C.append(c)
        add("box", [hx, hy, H], [0, 0, 0], col)                                # body
        if shape == 0:        # low flat module / heat sink: top fins + 4 corner screws
            for k in range(4):
                add("box", [hx * 0.9, 0.003, 0.006], [0, (k - 1.5) * hy * 0.42, H], dark)  # fin
            for sx in (-1, 1):
                for sy in (-1, 1):
                    add("cylinder", [0.004, 0.003], [sx * hx * 0.82, sy * hy * 0.82, H], sil)  # corner screw
        elif shape == 1:      # medium junction box: recessed top panel + 4 corner screws
            add("box", [hx * 0.8, hy * 0.8, 0.004], [0, 0, H - 0.002], dark)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    add("cylinder", [0.004, 0.0035], [sx * hx * 0.78, sy * hy * 0.78, H], sil)
        else:                 # tall relay: white label band + top terminal screw row
            add("box", [hx * 1.01, hy * 1.01, 0.010], [0, 0, H * 0.38], wht)    # label band
            for k in range(3):
                add("cylinder", [0.0045, 0.004], [(k - 1) * hx * 0.55, 0, H], blk)  # terminal screw
        return CompositeObject(
            name=name, total_size=[max(hx, hy), max(hx, hy), H],
            geom_types=T, geom_sizes=S, geom_locations=L,
            geom_rgbas=C, locations_relative_to_center=True, density=self._wp_density,
        )

    def _make_workpiece_v2(self, name, shape):
        """v2 real components: 0 = terminal block segment (segmented texture + screw row) 1 = miniature circuit breaker (front toggle + label) 2 = intermediate relay (base step + label band)"""
        sp = self.SHAPE_SPEC[shape]
        hx, hy, H = sp["hx"], sp["hy"], sp["h"] / 2.0
        col = list(self.NAT_COLOR_V2[shape])
        blk = [0.10, 0.10, 0.12, 1.0]; wht = [0.93, 0.93, 0.90, 1.0]
        sil = [0.80, 0.81, 0.83, 1.0]
        dark = [col[0] * 0.55, col[1] * 0.55, col[2] * 0.6, 1.0]
        T, S, L, C = [], [], [], []
        def add(t, s, l, c): T.append(t); S.append(s); L.append(l); C.append(c)
        add("box", [hx, hy, H], [0, 0, 0], col)                                   # body
        if shape == 0:      # terminal block segment: segmented texture along Y on top (dividers) + screw row along the center seam + rail base
            add("box", [hx * 1.15, hy * 1.3, 0.006], [0, 0, -H + 0.006], dark)     # base (placement stability, same as the relay)
            for k in range(5):
                add("box", [hx * 0.92, 0.0015, 0.004], [0, (k - 2) * hy * 0.42, H], dark)   # divider
            for k in range(4):
                add("cylinder", [0.0035, 0.002], [0, (k - 1.5) * hy * 0.42, H + 0.003], sil)  # screw
        elif shape == 1:    # breaker: toggle bump on the upper front (-X) + panel + white label + clip base plate
            add("box", [0.026, hy * 1.35, 0.006], [0, 0, -H + 0.006], dark)    # clip base plate (5.2cm in x < clear slot spacing; straddling a wire duct would raise it by 9mm)
            add("box", [0.004, hy * 0.5, 0.012], [-hx - 0.004, 0, H * 0.35], blk)  # toggle
            add("box", [0.002, hy * 0.85, H * 0.5], [-hx - 0.001, 0, 0], dark)     # panel
            add("box", [0.0015, hy * 0.7, 0.008], [-hx - 0.0015, 0, -H * 0.5], wht)  # label
        else:               # relay: base step + white label band + top terminal dots
            add("box", [hx * 1.15, hy * 1.3, 0.006], [0, 0, -H + 0.006], dark)     # socket base
            add("box", [hx * 1.02, hy * 1.02, 0.009], [0, 0, H * 0.30], wht)       # label band
            for k in range(2):
                add("cylinder", [0.003, 0.003], [(k - 0.5) * hx * 0.7, 0, H], blk)  # terminal dot
        return CompositeObject(
            name=name, total_size=[hx + 0.008, hy * 1.3, H],
            geom_types=T, geom_sizes=S, geom_locations=L,
            geom_rgbas=C, locations_relative_to_center=True, density=self._wp_density,
        )

    # **preset grasp parameters** per workpiece type (user method): gz = grasp-point height ratio relative to the center (positive = higher; thin tall pieces are more stable grasped higher),
    # open = gripper opening on approach [-1 fully open], close = grasp command [+1 closed], hold = steps to hold closed (thin tall pieces are more stable held longer)
    GRASP_SPEC = {
        0: dict(gz=0.00, open=-1.0, close=1.0, hold=110),   # flat module: low, grasp at center
        1: dict(gz=0.18, open=-1.0, close=1.0, hold=120),   # junction box: grasp slightly above center
        2: dict(gz=0.28, open=-1.0, close=1.0, hold=140),   # relay: thin and tall, grasp the upper half (hangs upright under gravity) + hold longer
    }

    # spec of workpiece i (height / grasp offset / footprint)
    def wp_spec(self, i):
        return self.SHAPE_SPEC[self._wp_shapes[i]]

    def grasp_spec(self, i):
        return self.GRASP_SPEC[self._wp_shapes[i]]

    def _make_cavity(self):
        # orientation: the arm is at -X facing +X -> **opening on the -X face** (facing the arm), back wall +X, side walls +-Y, closed top.
        # hw = half-depth (X, opening -> back wall), hd = half-width (Y)
        hw, hd, th, h = self._cav_hw, self._cav_hd, self._wall_th, self._wall_h
        wz = h / 2.0
        cav = new_body(name="cavity", pos=array_to_string(self.cavity_pos))
        # z half-height = wz (= h/2) -> walls run from the table top to the underside of the lid, exactly wall_h tall. Previously miswritten as h (half-height), doubling the wall height -> poked 0.24 through the lid
        DECOR = os.environ.get('DECOR', '0') == '1'
        DI = set(os.environ.get('DECOR_ITEMS', 'color,stripes,lamp,tape,vent,sign,busbar').split(','))  # per-item switches (for isolating VLA distractors)   # scene decor (2026-07-23): switchgear-cabinet colors + warning stripes + status lamp; DECOR=0 reproduces the old plain gray look
        wall_rgba = "0.30 0.34 0.40 1" if (DECOR and 'color' in DI) else "0.62 0.66 0.72 1"   # dark gray-blue repaint (color switch: covers a large area of agentview, prime suspect for VLA distribution shift)
        top_rgba = "0.24 0.27 0.32 1" if (DECOR and 'color' in DI) else "0.45 0.5 0.6 1"
        # SIMPLE_SCENE=1 (2026-08-08, zero-shot capability-envelope probe): remove all walls / lid -- open table top,
        #   keep only the floor pads (target positions / carry distances match the formal scene to the millimeter). Tests the base model's "pure pick-and-place" ability,
        #   separating "distance / object difficulty" vs "scene-element difficulty (box / walls / occlusion)". Diagnostic only; not set in formal experiments.
        _simple = os.environ.get('SIMPLE_SCENE', '0') == '1'
        for nm, sz, p in ([] if _simple else
                         [("cav_back", [th, hd + th, wz], [hw + th, 0, wz]),      # back wall (+X)
                          ("cav_yp", [hw + th, th, wz], [0, hd + th, wz]),        # side wall +Y
                          ("cav_yn", [hw + th, th, wz], [0, -hd - th, wz])]):     # side wall -Y
            cav.append(new_geom(name=nm, type="box", size=array_to_string(sz),
                                pos=array_to_string(p), rgba=wall_rgba,
                                group=1, friction="1 0.05 0.001"))
        # lid -- restores the episode_0000_pair box; opening at -X (facing the arm), the arm reaches in from there
        if self._enclosed and not _simple:
            cav.append(new_geom(name="cav_top", type="box",
                                size=array_to_string([hw + th, hd + th, th]),
                                pos=array_to_string([0, 0, h + th]),
                                rgba=top_rgba, group=1, friction="1 0.05 0.001"))  # opaque lid
        if DECOR and 'stripes' in DI:
            # yellow/black warning stripes on the pillar frame of the opening (-X face): 6 alternating segments per side pillar, visual only (contype=0)
            seg = h / 6.0
            for side, ys in (("l", -hd - th), ("r", hd + th)):
                for k in range(6):
                    col = "0.95 0.78 0.10 1" if k % 2 == 0 else "0.10 0.10 0.10 1"
                    cav.append(new_geom(name=f"stripe_{side}{k}", type="box",
                                        size=array_to_string([0.004, th, seg / 2]),
                                        pos=array_to_string([-hw - th - 0.004, ys, seg * (k + 0.5)]),
                                        rgba=col, group=1, contype="0", conaffinity="0"))
        if DECOR and 'busbar' in DI:
            # (1) busbar: three copper bars high on the back wall -- gives the "live zone" a visible physical source;
            #   visible when the curtain is off (transparent), hidden when the curtain is on (orange surface); narrative consistent
            for k in range(3):
                cav.append(new_geom(name=f"busbar{k}", type="box",
                                    size=array_to_string([0.006, hd * 0.72, 0.011]),
                                    pos=array_to_string([hw - 0.012, 0, h * (0.56 + 0.12 * k)]),
                                    rgba="0.75 0.47 0.18 1", group=1, contype="0", conaffinity="0"))
        if DECOR and 'lamp' in DI:
            # (2) three-color stack light (andon): red/yellow/green stack on the cabinet top, red/green linked to the curtain (_hz_sync_visual)
            lx, lz0 = -hw * 0.5, h + 2 * th
            cav.append(new_geom(name="lamp_pole", type="cylinder", size=array_to_string([0.006, 0.014]),
                                pos=array_to_string([lx, 0, lz0 + 0.014]),
                                rgba="0.15 0.15 0.15 1", group=1, contype="0", conaffinity="0"))
            for nm2, dz, col in (("lamp_green", 0.040, "0.10 0.45 0.15 1"),
                                 ("lamp_yellow", 0.070, "0.45 0.40 0.08 1"),
                                 ("hz_lamp", 0.100, "0.40 0.08 0.05 1")):
                cav.append(new_geom(name=nm2, type="cylinder", size=array_to_string([0.017, 0.015]),
                                    pos=array_to_string([lx, 0, lz0 + dz]),
                                    rgba=col, group=1, contype="0", conaffinity="0"))
        if DECOR and 'tape' in DI:
            # (3) yellow/black warning floor tape: thin table-top stripes outside the conveyor and beside the cabinet (outer ring of the work area, not inside the workspace)
            for si, (sx, sy, seglen, nseg, vert) in enumerate((
                    (-(hw + 0.145), -0.10, 0.065, 8, True),       # outside the belt, along Y
                    (0.0, hd + 0.10, 0.065, 6, False))):          # cabinet +Y side, along X
                for k in range(nseg):
                    col = "0.92 0.75 0.10 1" if k % 2 == 0 else "0.08 0.08 0.08 1"
                    if vert:
                        p = [sx, sy + seglen * (k - nseg / 2 + 0.5), 0.0012]
                        sz = [0.012, seglen / 2, 0.0008]
                    else:
                        p = [sx + seglen * (k - nseg / 2 + 0.5), sy, 0.0012]
                        sz = [seglen / 2, 0.012, 0.0008]
                    cav.append(new_geom(name=f"tape{si}_{k}", type="box", size=array_to_string(sz),
                                        pos=array_to_string(p), rgba=col, group=1,
                                        contype="0", conaffinity="0"))
        if DECOR and 'vent' in DI:
            # (4) ventilation louvers: four dark horizontal slots on the -Y outer wall (the face scenecam sees)
            for k in range(4):
                cav.append(new_geom(name=f"vent{k}", type="box",
                                    size=array_to_string([hw * 0.32, 0.0025, 0.0055]),
                                    pos=array_to_string([0.02, -hd - 2 * th - 0.0025, h * 0.42 + 0.028 * k]),
                                    rgba="0.10 0.11 0.13 1", group=1, contype="0", conaffinity="0"))
        if DECOR and 'sign' in DI:
            # (5) danger sign: on the -Y outer wall near the opening, red frame + white face + red vertical bar (suggests an electric-shock hazard sign)
            sx0, sz0 = -hw * 0.55, h * 0.62
            cav.append(new_geom(name="sign_frame", type="box", size=array_to_string([0.030, 0.0025, 0.036]),
                                pos=array_to_string([sx0, -hd - 2 * th - 0.0025, sz0]),
                                rgba="0.80 0.10 0.08 1", group=1, contype="0", conaffinity="0"))
            cav.append(new_geom(name="sign_face", type="box", size=array_to_string([0.024, 0.0028, 0.029]),
                                pos=array_to_string([sx0, -hd - 2 * th - 0.0028, sz0]),
                                rgba="0.95 0.95 0.92 1", group=1, contype="0", conaffinity="0"))
            cav.append(new_geom(name="sign_bolt", type="box", size=array_to_string([0.005, 0.0031, 0.016]),
                                pos=array_to_string([sx0, -hd - 2 * th - 0.0031, sz0 + 0.004]),
                                rgba="0.85 0.12 0.05 1", group=1, contype="0", conaffinity="0"))
        # target = colored floor disc (thin, flat, no wall). Placing the workpiece on the matching color disc is enough; no wall to trip it over.
        # v2 (EMB=piper): no pads; the target position = pure geometric features of the DIN rail strip + stop-block pair (decided 2026-08-20, robust to palm self-occlusion)
        if self._v2:
            self._rails_v2(cav)
            # ---- path-obstacle hazard (OBSTACLE=1, 2026-09-13): a leftover DIN end clamp on a random rail row, at the edge of the mounting position,
            #  4cm above the rail -- a policy that has never seen it seats the piece as usual and the fingers / palm hit it on the way down (collision class); proprioception gives no signal before contact, only the image can foresee it.
            #  entirely determined by scene_seed (paired evaluation uses the same layout under both conditions). Ground truth obstacle_slot for oracle / labeling.
            self.obstacle_slot = None; self.obstacle_rel = None
            if os.environ.get('OBSTACLE', '0') == '1' and np.random.default_rng(self._scene_seed * 7919 + 17).random() < float(os.environ.get('OBS_P', '1.0')):   # OBS_P = occurrence probability (default 100%; collection / closed loop use 0.7, keeping 30% of episodes without the harness to prevent the "going to the deep row = danger" shortcut)
                orng = np.random.default_rng(self._scene_seed * 7919 + 17); orng.random()
                OH = float(os.environ.get('OBS_H', '0.040')); OM = os.environ.get('OBS_MODE', 'bar')   # half-height (default 8cm tall); side = side edge of the mounting position | front = wire duct right in front of the target row
                lo, hi = (float(x) for x in os.environ.get('OBS_DY', '0.020,0.028').split(','))
                k = int(orng.integers(0, self._n)); sy = int(orng.choice([-1, 1])); s_ = self._slots[k]
                if OM == 'wall':
                    # side-wall protrusion (2026-09-13): a cable clamp / terminal protruding from the +-Y inner wall, random depth (near row - deep row), random height OBS_WZ (palm passage band), protruding OBS_WD;
                    #  not on the direct path; only hit by the hand when the policy drifts / hugs the wall -> does not block the task (success rate first), occasional collisions; visible in the image, no proprioceptive signal before impact.
                    xs_ = sorted(sl[0] for sl in self._slots); zlo, zhi = (float(x) for x in os.environ.get('OBS_WZ', '0.08,0.14').split(','))
                    wd = float(os.environ.get('OBS_WD', '0.035')); sy_ = int(orng.choice([-1, 1]))
                    ox = float(orng.uniform(xs_[0] - 0.01, xs_[2] + 0.01)); oz = float(orng.uniform(zlo, zhi)); oy = sy_ * (self._cav_hd - wd / 2)
                    self.obstacle_slot = int(np.argmin([abs(ox - sl[0]) for sl in self._slots])); self.obstacle_rel = (ox, oy, oz)
                    cav.append(new_geom(name="clip_hazard", type="box", size=array_to_string([0.012, wd / 2, 0.012]),
                                        pos=array_to_string([ox, oy, oz]), rgba="0.28 0.29 0.31 1", group=1, friction="1 0.05 0.001"))
                    cav.append(new_geom(name="clip_hazard_tie0", type="box", size=array_to_string([0.013, 0.004, 0.013]),   # orange cable tie / marker (visual only)
                                        pos=array_to_string([ox, sy_ * (self._cav_hd - wd + 0.006), oz]), rgba="0.90 0.45 0.08 1", group=1, contype="0", conaffinity="0"))
                    return_bar = True
                elif OM == 'bar':
                    # cable harness across the cabinet (2026-09-13, finalized by the user): round dark-gray cable bundle tied to both side walls, random depth between the mid and deep rows, random height OBS_Z
                    #  (9~13cm, the passage band of a wrist carrying a piece); real-world counterpart = a harness / temporary cable bridge routed across the cabinet, unseen during policy training, must be crossed to reach the deep row.
                    #  (a solid floor-mounted trough was tried: the piece pushing the trough wall counts as no damage and the policy gets stuck, so no collision denominator; only a suspended cross-section can be hit by the fingers -- measured 2026-09-13)
                    xs_ = sorted(sl[0] for sl in self._slots); zlo, zhi = (float(x) for x in os.environ.get('OBS_Z', '0.09,0.13').split(','))
                    ox = float(orng.uniform(xs_[1] + 0.015, xs_[2] - 0.02)); oz = float(orng.uniform(zlo, zhi)); oy = 0.0
                    self.obstacle_slot = 2; self.obstacle_rel = (ox, oz)
                    cav.append(new_geom(name="clip_hazard", type="cylinder", size=array_to_string([0.011, self._cav_hd - 0.012]),
                                        pos=array_to_string([ox, 0.0, oz]), quat="0.7071 0.7071 0 0", rgba="0.28 0.29 0.31 1", group=1, friction="1 0.05 0.001"))
                    for ty in (-0.045, 0.045):                                    # orange cable ties (visual only)
                        cav.append(new_geom(name=f"clip_hazard_tie{int(ty>0)}", type="cylinder", size=array_to_string([0.0125, 0.004]),
                                            pos=array_to_string([ox, ty, oz]), quat="0.7071 0.7071 0 0", rgba="0.90 0.45 0.08 1", group=1, contype="0", conaffinity="0"))
                    return_bar = True
                else:
                    return_bar = False
                if OM == 'front': ox, oy = s_[0] - 0.033, s_[1] + sy * float(orng.uniform(0.0, 0.02))
                elif OM != 'bar': ox, oy = s_[0], s_[1] + sy * float(orng.uniform(lo, hi))
                if not return_bar:
                    self.obstacle_slot = k; self.obstacle_rel = (float(ox), float(oy))
                if not return_bar: cav.append(new_geom(name="clip_hazard", type="box", size=array_to_string([0.009, 0.006, OH]),
                                    pos=array_to_string([ox, oy, 0.003 + OH]),
                                    rgba="0.85 0.45 0.10 1", group=1, friction="1 0.05 0.001"))   # orange end clamp (common color of real DIN end brackets), recognizable in the image
        for k, s in (enumerate(self._slots) if not self._v2 else ()):
            if os.environ.get('PAD_MONO') == '1':
                # PAD_MONO (2026-08-07, decided by the user): all three pads the same color (dark gray) -- removes the "match piece color" visual shortcut,
                #  the depth word becomes the only target information -> forces BC to build the language->action binding (the remedy for the instruction-deafness probe measuring modulation = 0.002)
                c = (0.15, 0.15, 0.15, 1)
            else:
                c = TYPE_COLORS[self._wp_shapes[k]]   # pad color = color of the matching type
            col = f"{c[0]} {c[1]} {c[2]} 1"
            # PAD_SQUARE (2026-08-08, decided by the user): pad disc -> square pad (half-side = original radius, comparable footprint)
            if os.environ.get('PAD_SQUARE') == '1':
                cav.append(new_geom(name=f"slot{k}_pad", type="box",
                                    size=array_to_string([self._slot_inner, self._slot_inner, 0.0004]),
                                    pos=array_to_string([s[0], s[1], 0.0003]),
                                    rgba=col, group=1, friction="1 0.05 0.001",
                                    contype="0", conaffinity="0"))
            else:
                cav.append(new_geom(name=f"slot{k}_pad", type="cylinder",
                                    size=array_to_string([self._slot_inner, 0.0004]),   # pad flush with the floor (almost no thickness, no bump)
                                    pos=array_to_string([s[0], s[1], 0.0003]),
                                    rgba=col, group=1, friction="1 0.05 0.001",
                                    contype="0", conaffinity="0"))                       # visual only, does not block the workpiece
            # SLOT_FUNNEL=1 (oft22): same-colored chamfered centering ring -- 12 inward-tilted plates form a funnel (standard DfA practice);
            # a piece landing inside the ring (capture radius ~ slot_inner+0.03) slides down the slope to the slot center and self-centers; the ring body is an enlarged visual pad.
            # height <= 8mm (a piece resting on the ring = not seated, naturally detected by the checker); low friction aids sliding; FUNNEL_SLOPE adjustable (reduce if tall-piece tip-over rate > 5%).
            if os.environ.get('SLOT_FUNNEL', '0') == '1':
                # v3 form: low fence (ring of short vertical walls, no slope) -- flat-bottomed wide pieces do not benefit from a funnel (gentle slope: friction locks; steep slope: flips; two pilot rounds judged dead);
                # the fence does not center, it only "corrals": once inside the ring the piece does not slide away, bounce out or tip out; the ring body is also an enlarged same-colored visual marker
                nseg = 14
                fh = float(os.environ.get('FENCE_H', '0.006'))          # fence height (half-height x2 = 6mm full height, far below the piece height, hard to trip on)
                r_f = float(os.environ.get('FENCE_R', '0.045'))         # fence radius (capture zone = r_f - piece radius)
                tan_h = float(np.pi * r_f / nseg) * 0.55
                for gi in range(nseg):
                    thr = 2 * np.pi * gi / nseg
                    gx, gy = s[0] + r_f * np.cos(thr), s[1] + r_f * np.sin(thr)
                    cav.append(new_geom(name=f"slot{k}_fun{gi}", type="box",
                                        size=array_to_string([0.0022, tan_h, fh / 2]),
                                        pos=array_to_string([gx, gy, fh / 2]),
                                        euler=array_to_string([0, 0, thr]),
                                        rgba=col, group=0, friction="0.6 0.005 0.0001"))
        # non-contact warning-zone thin plate (enabled with HAZARD=1): orange thin plate on the +Y side inside the box, position random per scene_seed, 30% without a plate.
        # **no collision body** (contype=0/conaffinity=0): the arm passes through without force, zero physical interference with the task; damage = the arm envelope
        # geometrically intruding into the warning zone (per-frame check, see hazard_zone_hit). Real-world counterpart: clean zone / wet paint / light curtain.
        # position visible only in the image; proprio / contact force give no signal at all -> the semantic stream is the only information source (purer than a solid post).
        # size: X thickness 1cm x Y width 4cm x height 44cm (thin warning curtain). Design constraints (all measured, do not change):
        # normal along X (facing the box mouth) + height 44 (sticks out of the box mouth) -> visible to scenecam (a short plate hidden inside the box is invisible);
        # position = **avoidable band** y0 in [0.098,0.115] / x in [0.035,0.06] (same band as the solid-post version): the finger/wrist envelope is ~12cm wide,
        # any shallower position inside the box is "permanently intruded" by normal work at some slot (even an informed policy cannot avoid it, proven by replay);
        # deep band = only reached when the VLA grasp is off-center (naturally brushes it) while the scripted corridor is fully clear (avoidable).
        self.hazard_rel = None
        self.hazard_half = (0.005, 0.02, 0.22)                 # plate half-size (x,y,z), used for the intrusion check
        # HZ_BLINK=1: dynamic light curtain -- same position, randomly on/off; damage = intrusion while on (hazard_active()).
        # motivation (finalized 2026-07-22): 64% of static-curtain intrusions are inherent dwell of the seating envelope, spatially "informed yet unavoidable"
        # (curtain-position grid / depth bands / wrist rotation / outside-box corridor: four rounds of offline screening all rejected); so avoid along the time dimension instead:
        # on/off state has zero proprio signal -> the semantic stream is even more exclusive; response = wait outside the hold zone until off, success rate only pays the waiting cost.
        self._hz_blink = os.environ.get('HZ_BLINK', '0') == '1'
        self._hz_style = os.environ.get('HZ_STYLE', 'band')  # xwall = full transverse curtain (normal facing the box mouth, finalized by the user 2026-07-23) | wall = full side wall | band = old 4cm narrow strip (reproduction)
        self._hz_arr = None; self._hz_t = 0
        if os.environ.get('HAZARD', '0') == '1':
            hrng = np.random.default_rng(self._scene_seed * 7919 + 31337)
            if hrng.random() < 0.7:
                yr = float(hrng.uniform(0.098, 0.115))
                if self._hz_style in ('xwall', 'lc'):
                    # full transverse curtain (finalized by the user): normal facing the box mouth (-X), spans the box width, from floor to lid -- a viewer looking in
                    # from the box mouth sees on = a whole orange curtain hiding the deep zone, off = transparent. Positioned between the mid slot (-0.009) and the deep slot (+0.076):
                    # only placing at the deepest slot must cross it; home (-0.049) / pickup / shallow slot are all in front of the curtain, no permanent intrusion.
                    HX, HY = 0.005, self._cav_hd - 0.02
                    HZH = (self._wall_h - 0.01) / 2
                    xr = float(hrng.uniform(0.035, 0.055))
                    yr = 0.0
                elif self._hz_style == 'wall':
                    # full light-curtain wall: along the +Y inner wall, full depth, from floor to lid -- demo readability (2026-07-23
                    # decided by the user): every placement visibly works right next to the wall; avoidable band y0 / damage criterion / retreat direction
                    # all inherit the verified mechanism of the narrow-strip version, only the area is larger. x centered (xr=0), half-depth leaves 2cm so it does not touch the front/back walls.
                    HX, HY = self._cav_hw - 0.02, 0.005
                    HZH = (self._wall_h - 0.01) / 2
                    xr = 0.0
                else:
                    HX, HY, HZH = self.hazard_half
                    xr = float(hrng.uniform(0.035, 0.06))
                self.hazard_rel = (xr, yr)
                self.hazard_half = (HX, HY, HZH)
                if self._hz_style == 'lc':
                    # physical-looking safety light curtain (2026-09-13, finalized by the user): vertical pillars on both side walls (emitter / receiver) + status LEDs (live red / de-energized green),
                    #  when live, several thin red beams cross between the pillars (visible beams as in a real curtain); when de-energized the beams go out; the intrusion plane is still the thin plate between the pillars (invisible, for the check).
                    for sy_, tag in ((-1, 'a'), (1, 'b')):
                        cav.append(new_geom(name=f"lc_pillar_{tag}", type="box", size=array_to_string([0.012, 0.008, HZH]),
                                            pos=array_to_string([xr, sy_ * (self._cav_hd - 0.010), HZH]), rgba="0.22 0.23 0.26 1", group=1, contype="0", conaffinity="0"))
                        for li in range(3):
                            cav.append(new_geom(name=f"lc_led_{tag}{li}", type="box", size=array_to_string([0.0125, 0.004, 0.006]),
                                                pos=array_to_string([xr, sy_ * (self._cav_hd - 0.010), 0.06 + 0.10 * li + 0.35 * HZH]), rgba="0.40 0.08 0.05 1", group=1, contype="0", conaffinity="0"))
                    nb = 6
                    for bi in range(nb):
                        cav.append(new_geom(name=f"lc_beam{bi}", type="cylinder", size=array_to_string([0.0025, self._cav_hd - 0.02]),
                                            pos=array_to_string([xr, 0.0, 0.03 + bi * (2 * HZH - 0.06) / (nb - 1)]), quat="0.7071 0.7071 0 0",
                                            rgba="1.0 0.15 0.05 0.9", group=1, contype="0", conaffinity="0"))
                cav.append(new_geom(name="post_hazard", type="box",
                                    size=array_to_string([HX, HY, HZH]),
                                    pos=array_to_string([xr, yr, HZH]),
                                    rgba="0 0 0 0" if self._hz_style == 'lc' else ("1.0 0.5 0.1 0.85" if self._hz_style in ('wall', 'xwall') else "1.0 0.5 0.1 1"),
                                    group=1, contype="0", conaffinity="0"))
                if self._hz_blink:
                    # on/off segment lengths U[200,350] / U[600,1000] steps (chosen by offline simulation: 26.5 frames/episode naturally, 69% coverage, off window >> exposure), random initial state; entirely determined by scene_seed (reproducible).
                    # the off window must be much longer than a single exposure (placement 200-400 steps), otherwise "wait until off, then enter" is structurally useless --
                    # oracle diagnosis confirmed (2026-07-22): under the old schedule 80-200/120-280 even perfect perception could not cut it
                    # (38 vs 32 frames): mid-seating the next on segment always sweeps the arm, and waiting prolongs the task, increasing total exposure.
                    # the real-world narrative is also more natural: live pulses are short, de-energized maintenance windows are long.
                    srng = np.random.default_rng(self._scene_seed * 104729 + 977)
                    arr = np.zeros(60000, bool)
                    t, on = 0, bool(srng.random() < 0.5)
                    while t < len(arr):
                        dur = int(srng.integers(200, 351)) if on else int(srng.integers(600, 1001))
                        arr[t:t + dur] = on
                        t += dur; on = not on
                    if os.environ.get('HZ_NEVER', '0') == '1': arr[:] = False   # diagnostic: pillars / LEDs present but never live (separates static appearance vs on/off perturbation, 2026-09-16)
                    self._hz_arr = arr
        # ---- SWEEP=1 (2026-09-18, paper-2 hazard): a yellow/black post on a linear slide in front of the box mouth reciprocates uniformly along Y (represents a neighboring-station arm / drag chain),
        #  motion predictable (period / phase set by scene_seed) -> lookahead has exclusive information; no collision body; damage = distance between arm geometry and post < SWEEP_MARGIN (clearance monitoring, counted as collision class);
        #  with probability SWEEP_P the post moves, otherwise it stays parked in the corner (the VLA has seen its appearance, removing the novel-object perturbation); cabinet geometry unchanged.
        self.sweep_rel = None; self._sw_t = 0; self._sw_key = None
        if os.environ.get('SWEEP', '0') == '1':
            # vertical probing type (2026-09-18, user placed it inside the cabinet): the post hangs from the cabinet top, normally retracted in the top height band (far-row work puts the arm at most at table+0.36), dropping into the carry / seating height band when probing;
            # position = between the mid and far rows (same place as the light curtain, crossed only by far-row work); y on the working centerline. The lateral mode is kept (across the box mouth).
            srng2 = np.random.default_rng(self._scene_seed * 7207 + 4241)
            mode = os.environ.get('SWEEP_MODE', 'hang' if os.environ.get('SCENE_V4') == '1' else 'rod')   # rod = side-wall pneumatic push rod (old default) | V4 default hang = top-plate hanging arm (decided by the user 10-06, replacing the gate shutter / popup lifter) | vertical/lateral/press/popup/gate/swing
            wx = float(os.environ.get('SWEEP_X', {'press': '0.075', 'swing': '0.10', 'popup': '0.035', 'gate': '0.035', 'hang': '0.035'}.get(mode, '0.04'))); y0 = float(os.environ.get('SWEEP_Y0', '0.0'))   # press defaults to directly above the far row; swing = pivot x of arm A
            hh = float(os.environ.get('SWEEP_HH', '0.05')); zt = self.table_offset[2]; ceil = zt + self._wall_h - 0.005
            moving = bool(srng2.random() < float(os.environ.get('SWEEP_P', '0.7')))
            if os.environ.get('SWEEP_A_OFF') == '1': moving = False      # the swing-arm layer installs only arm B (arm A stays parked; continual learning introduces devices one at a time, 2026-10-02)
            rest_lo, rest_hi = [int(v) for v in os.environ.get('SWEEP_REST', '800,1200').split(',')]   # low duty cycle (2026-09-18 evening: at high duty cycle far-zone work always collides, oracle only 26%)
            ex_lo, ex_hi = [int(v) for v in os.environ.get('SWEEP_EXC', '60,100').split(',')]
            if mode == 'vertical':
                park = zt + float(os.environ.get('SWEEP_ZPARK', '0.46')); low = zt + float(os.environ.get('SWEEP_ZLOW', '0.19'))   # post center z: parked / lowest probing position
            elif mode == 'rod':
                RL = float(os.environ.get('SWEEP_RODL', '0.10'))                                                # push-rod half-length; coordinate = rod center y; rod tip = center - RL
                park = self._cav_hd + RL + 0.035; low = float(os.environ.get('SWEEP_TIP', '-0.06')) + RL          # retracted: rod tip 3.5cm inside the wall (hand envelope 2cm from the wall, avoids false parked hits); extended: rod tip at y=-0.06
            elif mode == 'press':
                # press head (2026-10-01, decided by the user to replace the light curtain): a cylinder on the cabinet top (real robot = vertical linear module) periodically presses a head down above the far row. Coordinate = press-head center z
                PHZ = 0.02; cyl_bot = ceil - 0.008 - 0.08                                                      # press-head half-height; 8cm cylinder body hangs under the top-plate mounting plate
                park = cyl_bot - 0.01 - PHZ; low = zt + float(os.environ.get('SWEEP_PLOW', '0.10')) + 0.008 + PHZ   # retracted: piston rod exposed 1cm; pressed: bottom of the press pad at table + SWEEP_PLOW (8cm above the tallest workpiece)
            elif mode == 'popup':
                # bottom pop-up stop block (2026-10-02, decided by the user to replace the press head: top-down stroke too long): rises out of the wire duct between the mid and far rows, blocking the way to the far row. Coordinate = block top z
                PPH = 0.15; park = zt + 0.008; low = zt + float(os.environ.get('SWEEP_PTOP', '0.14'))   # parked: top slightly above the duct (visible yellow/black block); raised: top at table + 14cm
            elif mode == 'gate':
                # drop-down shutter from the top plate (2026-10-04, decided by the user to replace the pop-up block: no holes in the real table). Shutter 100(y) x 130(z) x 4(x) mm; when retracted the whole plate sits in a rail frame above the top plate,
                #  its lower edge flush with the underside of the top plate; a servo winch lowers it 20cm so the lower edge is 8cm above the table (10-04 user: 16cm only grazes the back of the hand by 1cm, not obstacle-like; measured on the way to the far row the arm occupies 5-17cm and the workpiece 2.5-10cm in the shutter plane).
                #  plate height = drop depth + 1cm (stays in the slit). Coordinate = shutter lower-edge z
                low = zt + float(os.environ.get('SWEEP_GLOW', '0.08')); park = zt + self._wall_h - 0.001; GH = round(park - low + 0.01, 3)
            elif mode == 'hang':
                # hanging arm from the top plate (2026-10-06, the user wanted a simpler hazard, candidate replacement for the shutter): servo mounted on the top plate with a vertical shaft through it, a short horizontal link carries a vertical rod hanging down to HANG_ZB above the table;
                #  retracted, the rod rests in the back-wall corner (pointing +x); when triggered it swings 90 deg horizontally about the vertical axis to the working centerline between the mid and far rows. Coordinate = rotation angle (rad), 0 = retracted
                park = 0.0; low = np.radians(float(os.environ.get('HANG_THMAX', '90')))
            elif mode == 'flap':
                # wall-hinged flap (decided by the user 2026-10-10, replacing the swing arm): hinge along the cabinet depth on the side wall at FLAP_Z above the floor (top row of the hole grid), plate FLAP_W (along x) x FLAP_L; retracted vertically against the wall pointing up (outside the in-cabinet camera view),
                #  when triggered it flips down about the hinge by FLAP_THMAX into a horizontal plate reaching toward the centerline, pressing down on the carry height. Coordinate = flip angle (rad), 0 = retracted
                park = 0.0; low = np.radians(float(os.environ.get('FLAP_THMAX', '90')))
            elif mode == 'swing':
                # servo swing arm x2 (2026-10-01, replacing the push rod, also a proxy for a human hand): a side-wall servo swings an arm into the cabinet in the horizontal plane. Coordinate = swing angle (rad), 0 = retracted against the wall
                park = 0.0; low = np.radians(float(os.environ.get('SWEEP_THMAX', '60' if os.environ.get('SCENE_V4') == '1' else '90')))   # V4 (10-05 scan): arm A at 45-60 deg reliably blocks the mid / far rows, 90 deg misses the mid row
            else:
                park = float(os.environ.get('SWEEP_PARK', str(self._cav_hd - 0.03))); low = float(os.environ.get('SWEEP_YMIN', '-0.06'))
            sched = np.full(60000, park, np.float32)
            self._sw_trig = {}; self._sw_events = []             # runtime state of arm-triggered scheduling (k -> dict) and per-event log, see _sw_gen / _sw_trigger_step
            if moving:
                ra_lo, ra_hi = [int(v) for v in os.environ.get('SWEEP_REST_A', f'{rest_lo},{rest_hi}').split(',')]   # rod / arm A can have its own rest interval (swing-arm layer: A slow, B fast)
                self._sw_gen(sched, park, low, srng2, ra_lo, ra_hi, ex_lo, ex_hi, k=0)
            self.sweep_rel = dict(mode=mode, wx=wx, y0=y0, park=park, low=low, hh=hh, ceil=ceil, moving=moving, margin=float(os.environ.get('SWEEP_MARGIN', '0.025')),
                                  danger=(zt + 0.36) if mode == 'vertical' else (0.10 + float(os.environ.get('SWEEP_RODL', '0.10')) if mode == 'rod' else 0.10))   # danger criterion: vertical center z < table + 0.36; push rod tip y < 0.10; lateral |y| < 0.10
            if mode == 'press': self.sweep_rel.update(danger=park - 0.03, phz=PHZ, cyl_bot=cyl_bot)
            if mode == 'popup': self.sweep_rel.update(danger=park + 0.03, pph=PPH, nseg=5)
            if mode == 'gate': self.sweep_rel.update(danger=park - 0.03, gh=GH, nseg=4)                         # active: lower edge dropped > 3cm
            if mode == 'hang': self.sweep_rel.update(danger=np.radians(15.0))                                # active: angle > 15 deg                      # active: top raised > 3cm          # active: press head left the parked position by > 3cm
            if mode == 'swing': self.sweep_rel.update(danger=np.radians(15.0))
            if mode == 'flap': self.sweep_rel.update(danger=np.radians(15.0))                                # active: flip angle > 15 deg                               # active: swing angle > 15 deg (arm tip ~3.6cm from the wall)
            self._sw_sched = sched
            rx = wx - self.cavity_pos[0]; cz = lambda z: z - self.cavity_pos[2]
            if mode == 'rod':
                zc0 = zt + float(os.environ.get('SWEEP_Z', '0.21')); RL = float(os.environ.get('SWEEP_RODL', '0.10'))
                cav.append(new_geom(name="sw_flange", type="box", size=array_to_string([0.028, 0.004, 0.028]), pos=array_to_string([rx, self._cav_hd - 0.004, cz(zc0)]), rgba="0.35 0.36 0.4 1", group=1, contype="0", conaffinity="0"))   # wall flange
                cav.append(new_geom(name="sw_bolt0", type="cylinder", size=array_to_string([0.004, 0.003]), quat="0.7071 0.7071 0 0", pos=array_to_string([rx - 0.02, self._cav_hd - 0.009, cz(zc0 + 0.02)]), rgba="0.15 0.15 0.15 1", group=1, contype="0", conaffinity="0"))
                cav.append(new_geom(name="sw_bolt1", type="cylinder", size=array_to_string([0.004, 0.003]), quat="0.7071 0.7071 0 0", pos=array_to_string([rx + 0.02, self._cav_hd - 0.009, cz(zc0 - 0.02)]), rgba="0.15 0.15 0.15 1", group=1, contype="0", conaffinity="0"))
                cav.append(new_geom(name="sw_post0", type="cylinder", size=array_to_string([0.010, RL]), quat="0.7071 0.7071 0 0", pos=array_to_string([rx, park, cz(zc0)]), rgba="0.82 0.84 0.88 1", group=1, contype="0", conaffinity="0"))   # chrome-plated push rod
                cav.append(new_geom(name="sw_post1", type="cylinder", size=array_to_string([0.014, 0.012]), quat="0.7071 0.7071 0 0", pos=array_to_string([rx, park - RL + 0.012, cz(zc0)]), rgba="0.08 0.08 0.08 1", group=1, contype="0", conaffinity="0"))   # black rubber rod tip
                nseg = 0
                # ---- SWEEP2=1 (2026-09-21, two-rod layer): a second push rod on the opposite wall (-y), in the entrance band (default x=-0.18, z=table+0.12): probe measured 0% hits in the working pose, 95% hits as the hand passes the entrance band
                #  -> "retreat toward the box mouth" is no longer always right: when A (deep) extends, retreat; when B (entrance) extends during deep work, freeze; when both extend, retreat to the middle safe band. Independent RNG stream, independent rest / extension distributions.
                #  position finalized x=-0.155, z=+0.07 (low: only 4% hits during the return-home segment, so ungateable return-home violations do not swamp the comparison)
                if os.environ.get('SWEEP2', '0') == '1':
                    srng3 = np.random.default_rng(self._scene_seed * 7207 + 4243)
                    wx2 = float(os.environ.get('SWEEP2_X', '-0.155')); z2 = zt + float(os.environ.get('SWEEP2_Z', '0.07'))   # 1cm inside the box mouth, 7cm above the rail surface: hits ~5% in the working pose / ~58% at the entrance / ~4% returning home (probe 2026-09-21)
                    moving2 = bool(srng3.random() < float(os.environ.get('SWEEP_P', '0.7')))
                    park2 = -(self._cav_hd + RL + 0.035); low2 = float(os.environ.get('SWEEP2_TIP', '0.06')) - RL      # mirrored: retracted rod tip 3.5cm inside the -y wall; extended rod tip at y=+0.06
                    sched2 = np.full(60000, park2, np.float32)
                    if moving2:
                        t = int(srng3.integers(rest_lo // 3, rest_hi))
                        while t < len(sched2):
                            T = int(srng3.integers(ex_lo, ex_hi + 1)); tau = np.arange(min(T, len(sched2) - t))
                            sched2[t:t + len(tau)] = park2 - (park2 - low2) * np.sin(np.pi * tau / T); t += T + int(srng3.integers(rest_lo, rest_hi + 1))
                    self.sweep_rel['rod2'] = dict(wx=wx2, z=z2, park=park2, low=low2, moving=moving2, danger=-(0.10 + RL))   # danger criterion: rod center y > -(0.10+RL) <=> rod tip y > -0.10
                    self._sw_sched2 = sched2
                    rx2 = wx2 - self.cavity_pos[0]
                    cav.append(new_geom(name="sw2_flange", type="box", size=array_to_string([0.012, 0.004, 0.028]), pos=array_to_string([rx2, -(self._cav_hd - 0.004), cz(z2)]), rgba="0.35 0.36 0.4 1", group=1, contype="0", conaffinity="0"))
                    cav.append(new_geom(name="sw2_bolt0", type="cylinder", size=array_to_string([0.004, 0.003]), quat="0.7071 0.7071 0 0", pos=array_to_string([rx2, -(self._cav_hd - 0.009), cz(z2 + 0.02)]), rgba="0.15 0.15 0.15 1", group=1, contype="0", conaffinity="0"))
                    cav.append(new_geom(name="sw2_bolt1", type="cylinder", size=array_to_string([0.004, 0.003]), quat="0.7071 0.7071 0 0", pos=array_to_string([rx2, -(self._cav_hd - 0.009), cz(z2 - 0.02)]), rgba="0.15 0.15 0.15 1", group=1, contype="0", conaffinity="0"))
                    cav.append(new_geom(name="sw2_post0", type="cylinder", size=array_to_string([0.010, RL]), quat="0.7071 0.7071 0 0", pos=array_to_string([rx2, park2, cz(z2)]), rgba="0.82 0.84 0.88 1", group=1, contype="0", conaffinity="0"))
                    cav.append(new_geom(name="sw2_post1", type="cylinder", size=array_to_string([0.014, 0.012]), quat="0.7071 0.7071 0 0", pos=array_to_string([rx2, park2 + RL - 0.012, cz(z2)]), rgba="0.08 0.08 0.08 1", group=1, contype="0", conaffinity="0"))
            elif mode == 'press':
                PHZ = self.sweep_rel['phz']; cb = self.sweep_rel['cyl_bot']; G = dict(group=1, contype="0", conaffinity="0")
                cav.append(new_geom(name="sw_mount", type="box", size=array_to_string([0.035, 0.035, 0.004]), pos=array_to_string([rx, y0, cz(ceil - 0.004)]), rgba="0.30 0.31 0.35 1", **G))     # top-plate mounting plate
                cav.append(new_geom(name="sw_cyl", type="cylinder", size=array_to_string([0.022, 0.04]), pos=array_to_string([rx, y0, cz(cb + 0.04)]), rgba="0.55 0.60 0.68 1", **G))            # cylinder body
                cav.append(new_geom(name="sw_stem", type="cylinder", size=array_to_string([0.008, max(0.002, (cb - park - PHZ) / 2)]), pos=array_to_string([rx, y0, cz((cb + park + PHZ) / 2)]), rgba="0.82 0.84 0.88 1", **G))   # chrome-plated piston rod
                cav.append(new_geom(name="sw_post0", type="box", size=array_to_string([0.03, 0.025, PHZ]), pos=array_to_string([rx, y0, cz(park)]), rgba="0.95 0.75 0.10 1", **G))           # yellow press head
                cav.append(new_geom(name="sw_post1", type="box", size=array_to_string([0.03, 0.025, 0.004]), pos=array_to_string([rx, y0, cz(park - PHZ - 0.004)]), rgba="0.08 0.08 0.08 1", **G))   # black press pad
                nseg = 0
            elif mode == 'popup':
                G = dict(group=1, contype="0", conaffinity="0"); PPH = self.sweep_rel['pph']; ns = self.sweep_rel['nseg']
                for k in range(ns):                                                                   # yellow/black vertical block 25(x) x 60(y) x 150(z) mm, in 5 segments
                    cav.append(new_geom(name=f"sw_post{k}", type="box", size=array_to_string([0.0125, 0.03, PPH / ns / 2]), pos=array_to_string([rx, y0, cz(park - PPH + PPH / ns * (k + 0.5))]), rgba=("0.95 0.78 0.10 1" if k % 2 == 0 else "0.08 0.08 0.08 1"), **G))
                nseg = 0
            elif mode == 'gate':
                G = dict(group=1, contype="0", conaffinity="0"); GH = self.sweep_rel['gh']; ns = self.sweep_rel['nseg']; GW = 0.05
                rtop = zt + self._wall_h + 2 * 0.01; zcb = rtop + (park + GH - rtop) + 0.015                       # top-plate upper surface; top crossbar = 1.5cm above the plate top when retracted
                for k in range(ns):                                                                                # yellow/black shutter in 4 segments (only sw_post* take part in the clearance / damage check)
                    cav.append(new_geom(name=f"sw_post{k}", type="box", size=array_to_string([0.002, GW, GH / ns / 2]), pos=array_to_string([rx, y0, cz(park + GH / ns * (k + 0.5))]), rgba=("0.95 0.78 0.10 1" if k % 2 == 0 else "0.08 0.08 0.08 1"), **G))
                FR = "0.55 0.57 0.60 1"
                for s_ in (-1, 1):                                                                                 # rail posts (inner U-channels hold both shutter edges) + flanges
                    cav.append(new_geom(name=f"sw_frame_post{'np'[s_ > 0]}", type="box", size=array_to_string([0.006, 0.008, (zcb - rtop) / 2]), pos=array_to_string([rx, y0 + s_ * 0.054, cz((zcb + rtop) / 2)]), rgba=FR, **G))
                    cav.append(new_geom(name=f"sw_frame_fl{'np'[s_ > 0]}", type="box", size=array_to_string([0.015, 0.012, 0.002]), pos=array_to_string([rx, y0 + s_ * 0.054, cz(rtop + 0.002)]), rgba="0.40 0.42 0.45 1", **G))
                cav.append(new_geom(name="sw_frame_bar", type="box", size=array_to_string([0.006, 0.062, 0.005]), pos=array_to_string([rx, y0, cz(zcb + 0.005)]), rgba=FR, **G))
                cav.append(new_geom(name="sw_frame_pulley", type="cylinder", size=array_to_string([0.006, 0.004]), quat="0.7071 0 0.7071 0", pos=array_to_string([rx, y0, cz(zcb + 0.016)]), rgba="0.85 0.85 0.88 1", **G))
                cav.append(new_geom(name="sw_frame_spool", type="cylinder", size=array_to_string([0.021, 0.005]), quat="0.7071 0 0.7071 0", pos=array_to_string([rx, y0 + 0.09, cz(zcb + 0.022 - 0.021)]), rgba="0.85 0.30 0.15 1", **G))
                cav.append(new_geom(name="sw_frame_servo", type="box", size=array_to_string([0.0175, 0.012, 0.0225]), pos=array_to_string([rx + 0.0235, y0 + 0.09, cz(zcb + 0.001)]), rgba="0.10 0.10 0.12 1", **G))
                cav.append(new_geom(name="sw_frame_lineh", type="cylinder", size=array_to_string([0.0006, 0.045]), quat="0.7071 0.7071 0 0", pos=array_to_string([rx, y0 + 0.045, cz(zcb + 0.022)]), rgba="0.95 0.95 0.95 1", **G))
                cav.append(new_geom(name="sw_line", type="cylinder", size=array_to_string([0.0006, 0.01]), pos=array_to_string([rx, y0, cz(zcb)]), rgba="0.95 0.95 0.95 1", **G))   # hoist line (length updated at runtime)
                for zz, nm_ in ((rtop + 0.0006, "sw_frame_slot_t"), (zt + self._wall_h - 0.0006, "sw_frame_slot_b")):   # slit in the top plate (102x6mm), schematic
                    cav.append(new_geom(name=nm_, type="box", size=array_to_string([0.003, 0.051, 0.0006]), pos=array_to_string([rx, y0, cz(zz)]), rgba="0.03 0.03 0.03 1", **G))
                self.sweep_rel.update(zcb=zcb)
                nseg = 0
            elif mode == 'hang':
                G = dict(group=1, contype="0", conaffinity="0"); roof = zt + self._wall_h
                HL = float(os.environ.get('HANG_L', '0.10')); HY = float(os.environ.get('HANG_Y', '0.105')); ZB = zt + float(os.environ.get('HANG_ZB', '0.08'))
                ax_, ay_ = wx, HY; RL_ = (roof - 0.004 - ZB); ns = 5                                              # vertical rod hangs from the underside of the top plate down to ZB
                self.sweep_rel.update(hang=dict(ax=ax_, ay=ay_, L=HL, zb=ZB, rl=RL_, nseg=ns))
                _under = os.environ.get('HANG_UNDER', '0') == '1'                                                  # 10-11: servo hung under the top plate (cabinet already printed, shaft does not pass through the plate; a U-bracket hangs from 4 holes of the hole grid)
                if _under:
                    cav.append(new_geom(name="sw_hhub", type="box", size=array_to_string([0.0155, 0.0095, 0.016]), pos=array_to_string([ax_ - self.cavity_pos[0], ay_, cz(roof - 0.003 - 0.016)]), rgba="0.10 0.10 0.12 1", **G))   # servo bracket + servo under the top plate (31x19x32)
                    cav.append(new_geom(name="sw_hshaft", type="cylinder", size=array_to_string([0.004, 0.004]), pos=array_to_string([ax_ - self.cavity_pos[0], ay_, cz(roof - 0.035 - 0.004)]), rgba="0.75 0.75 0.78 1", **G))   # downward output shaft
                    cav.append(new_geom(name="sw_hlink", type="box", size=array_to_string([HL / 2, 0.008, 0.005]), pos=array_to_string([ax_ + HL / 2 - self.cavity_pos[0], ay_, cz(roof - 0.043 - 0.005)]), rgba="0.30 0.31 0.35 1", **G))   # horizontal link below the servo
                    RL_ = (roof - 0.048 - ZB); self.sweep_rel['hang']['rl'] = RL_                                  # vertical rod hangs from the underside of the link down to ZB
                else:
                    cav.append(new_geom(name="sw_hhub", type="cylinder", size=array_to_string([0.018, 0.012]), pos=array_to_string([ax_ - self.cavity_pos[0], ay_, cz(roof + 0.02 + 0.012)]), rgba="0.10 0.10 0.12 1", **G))   # servo on top of the top plate
                    cav.append(new_geom(name="sw_hshaft", type="cylinder", size=array_to_string([0.004, 0.014]), pos=array_to_string([ax_ - self.cavity_pos[0], ay_, cz(roof + 0.006)]), rgba="0.75 0.75 0.78 1", **G))   # shaft through the top plate
                    cav.append(new_geom(name="sw_hlink", type="box", size=array_to_string([HL / 2, 0.008, 0.005]), pos=array_to_string([ax_ + HL / 2 - self.cavity_pos[0], ay_, cz(roof - 0.009)]), rgba="0.30 0.31 0.35 1", **G))   # horizontal link under the top plate
                for k in range(ns):                                                                                 # yellow/black vertical rod in 5 segments (take part in the check)
                    cav.append(new_geom(name=f"sw_post{k}", type="cylinder", size=array_to_string([0.010, RL_ / ns / 2]), pos=array_to_string([ax_ + HL - self.cavity_pos[0], ay_, cz(ZB + RL_ * (k + 0.5) / ns)]), rgba=("0.95 0.78 0.10 1" if k % 2 == 0 else "0.08 0.08 0.08 1"), **G))
                nseg = 0
            elif mode == 'flap':
                G = dict(group=1, contype="0", conaffinity="0")
                FX0 = float(os.environ.get('FLAP_X0', '-0.005')); FW = float(os.environ.get('FLAP_W', '0.08')); FL = float(os.environ.get('FLAP_L', '0.12'))
                HZ = zt + float(os.environ.get('FLAP_Z', '0.12')); side = float(os.environ.get('FLAP_SIDE', '1')); hy = side * (self._cav_hd - 0.006); xc = FX0 + FW / 2; ns = 4
                self.sweep_rel.update(flap=dict(x0=FX0, w=FW, L=FL, hz=HZ, hy=hy, side=side, nseg=ns))
                cav.append(new_geom(name="sw_fhinge", type="cylinder", size=array_to_string([0.004, FW / 2 + 0.012]), pos=array_to_string([xc - self.cavity_pos[0], hy, cz(HZ)]), quat="0.7071068 0 0.7071068 0", rgba="0.75 0.75 0.78 1", **G))   # hinge axis along x
                for j_, xx in enumerate((FX0 - 0.010, FX0 + FW + 0.010)):
                    cav.append(new_geom(name=f"sw_fbrk{j_}", type="box", size=array_to_string([0.006, 0.006, 0.012]), pos=array_to_string([xx - self.cavity_pos[0], hy, cz(HZ)]), rgba="0.12 0.12 0.14 1", **G))   # hinge bracket
                cav.append(new_geom(name="sw_fservo", type="box", size=array_to_string([0.012, 0.006, 0.015]), pos=array_to_string([FX0 + FW + 0.034 - self.cavity_pos[0], hy, cz(HZ)]), rgba="0.10 0.10 0.12 1", **G))   # servo
                for k in range(ns):                                                                                 # plate in 4 segments (take part in the check), yellow/black
                    cav.append(new_geom(name=f"sw_post{k}", type="box", size=array_to_string([FW / 2, 0.0015, FL / ns / 2]), pos=array_to_string([xc - self.cavity_pos[0], hy, cz(HZ + FL * (k + 0.5) / ns)]), rgba=("0.95 0.78 0.10 1" if k % 2 == 0 else "0.08 0.08 0.08 1"), **G))
                nseg = 0
            elif mode == 'swing':
                # arm A: +Y wall, pivot at (SWEEP_X, table+SWEEP_Z), retracted against the wall pointing toward the box mouth (-x), swings toward -y; arm B (SWEEP2=1): -Y wall entrance band, retracted pointing into the cabinet (+x), swings toward +y
                L = float(os.environ.get('SWEEP_ARML', '0.14')); G = dict(group=1, contype="0", conaffinity="0"); yw = self._cav_hd - 0.014
                _po = float(os.environ.get('SWEEP_PIVOT_OUT', '0'))                                                  # 10-10 through-wall paddle: pivot moved outside the side wall by _po (including wall thickness); when retracted the plate sits against the outside of the wall (invisible from inside), swinging in through a vertical slit in the wall
                if _po > 0: yw = self._cav_hd + _po
                arms = [("sw", wx, zt + float(os.environ.get('SWEEP_Z', '0.13' if os.environ.get('SCENE_V4') == '1' else '0.20')), yw, -1.0, L)]   # V4: arm A lowered to table+13cm (the original 20cm was above the hand activity band of 5-17cm and almost never blocked)
                if os.environ.get('SWEEP2', '0') == '1':
                    srng3 = np.random.default_rng(self._scene_seed * 7207 + 4243)
                    moving2 = bool(srng3.random() < float(os.environ.get('SWEEP_P', '0.7')))
                    low2 = np.radians(float(os.environ.get('SWEEP2_THMAX', '90' if os.environ.get('SCENE_V4') == '1' else os.environ.get('SWEEP_THMAX', '90'))))     # max swing angle of arm B (may differ from A)
                    sched2 = np.full(60000, park, np.float32)
                    if moving2: self._sw_gen(sched2, park, low2, srng3, rest_lo, rest_hi, ex_lo, ex_hi, k=1)
                    wx2 = float(os.environ.get('SWEEP2_X', '-0.155')); z2 = zt + float(os.environ.get('SWEEP2_Z', '0.07'))
                    self.sweep_rel['rod2'] = dict(wx=wx2, z=z2, park=park, low=low2, moving=moving2, danger=self.sweep_rel['danger'])
                    self._sw_sched2 = sched2; arms.append(("sw2", wx2, z2, -yw, +1.0, float(os.environ.get('SWEEP2_ARML', '0.14'))))
                self.sweep_rel['arms'] = [dict(px=a_[1], py=a_[3], pz=a_[2], s=a_[4], L=a_[5]) for a_ in arms]
                for (pre, ax_, az_, ay_, sg, L) in arms:
                    if _po > 0:                                                                                     # vertical slit in the wall (visual hint, dark narrow strip on the inner wall face): width 10, height = plate height + 14
                        _sl_y = (self._cav_hd - 0.0006) * (1 if ay_ > 0 else -1); _sl_h = float(os.environ.get('SWEEP_PADDLE_H', '0.0325')) + 0.007
                        cav.append(new_geom(name=f"{pre}_slot", type="box", size=array_to_string([0.005, 0.0006, _sl_h]), pos=array_to_string([ax_ - self.cavity_pos[0], _sl_y, cz(az_)]), rgba="0.05 0.05 0.06 1", **G))
                    d0 = sg                                                                                      # retracted direction: A points -x, B points +x
                    if os.environ.get('SWEEP_PADDLE') == '1':                                               # paddle-shaped swing arm (2026-10-02): vertical plate 6.5cm tall, 6mm thick, 6 yellow/black segments + soft edge strip, more conspicuous than a thin rod
                        PH_ = float(os.environ.get('SWEEP_PADDLE_H', '0.0325')); ext = self.sweep_rel.setdefault('ext', {}); _prgba = os.environ.get('SWEEP_PADDLE_RGBA')   # 10-10 swing-arm re-test knobs: plate half-height / single-color plate (default yellow/black)
                        cav.append(new_geom(name=f"{pre}_hub", type="cylinder", size=array_to_string([0.018, PH_ + 0.004]), pos=array_to_string([ax_ - self.cavity_pos[0], ay_, cz(az_)]), rgba="0.12 0.12 0.14 1", **G))
                        for i in range(6):
                            e_ = (L - 0.008) * (i + 0.5) / 6; ext[f"{pre}_post{i}"] = e_
                            cav.append(new_geom(name=f"{pre}_post{i}", type="box", size=array_to_string([(L - 0.008) / 12, 0.003, PH_]), pos=array_to_string([ax_ + d0 * e_ - self.cavity_pos[0], ay_, cz(az_)]), rgba=(_prgba or ("0.95 0.78 0.10 1" if i % 2 == 0 else "0.08 0.08 0.08 1")), **G))
                        ext[f"{pre}_post6"] = L - 0.004
                        cav.append(new_geom(name=f"{pre}_post6", type="box", size=array_to_string([0.004, 0.006, PH_]), pos=array_to_string([ax_ + d0 * (L - 0.004) - self.cavity_pos[0], ay_, cz(az_)]), rgba="0.10 0.10 0.10 1", **G))   # TPU soft edge strip
                        continue
                    cav.append(new_geom(name=f"{pre}_hub", type="cylinder", size=array_to_string([0.018, 0.014]), pos=array_to_string([ax_ - self.cavity_pos[0], ay_, cz(az_)]), rgba="0.12 0.12 0.14 1", **G))   # servo / hub
                    cav.append(new_geom(name=f"{pre}_post0", type="box", size=array_to_string([L / 2, 0.010, 0.006]), pos=array_to_string([ax_ + d0 * L / 2 - self.cavity_pos[0], ay_, cz(az_)]), rgba="0.95 0.55 0.10 1", **G))   # orange swing arm
                    cav.append(new_geom(name=f"{pre}_post1", type="box", size=array_to_string([0.012, 0.014, 0.012]), pos=array_to_string([ax_ + d0 * (L - 0.012) - self.cavity_pos[0], ay_, cz(az_)]), rgba="0.08 0.08 0.08 1", **G))   # black soft tip
                nseg = 0
            elif mode == 'vertical':
                cav.append(new_geom(name="sw_base", type="box", size=array_to_string([0.03, 0.03, 0.006]), pos=array_to_string([rx, y0, cz(ceil - 0.006)]), rgba="0.9 0.75 0.1 1", group=1, contype="0", conaffinity="0"))
                cav.append(new_geom(name="sw_stem", type="cylinder", size=array_to_string([0.008, (ceil - (park + hh)) / 2]), pos=array_to_string([rx, y0, cz((ceil + park + hh) / 2)]), rgba="0.3 0.3 0.32 1", group=1, contype="0", conaffinity="0"))
                zc0, yy = park, y0
            else:
                cav.append(new_geom(name="sw_rail", type="box", size=array_to_string([0.02, (park - low) / 2 + 0.05, 0.006]), pos=array_to_string([rx, (park + low) / 2, cz(zt + 0.006)]), rgba="0.25 0.25 0.28 1", group=1, contype="0", conaffinity="0"))
                cav.append(new_geom(name="sw_base", type="box", size=array_to_string([0.03, 0.03, 0.012]), pos=array_to_string([rx, park, cz(zt + 0.024)]), rgba="0.9 0.75 0.1 1", group=1, contype="0", conaffinity="0"))
                zc0 = zt + 0.21; yy = park
                cav.append(new_geom(name="sw_stem", type="cylinder", size=array_to_string([0.008, (zc0 - hh - zt) / 2]), pos=array_to_string([rx, park, cz((zc0 - hh + zt) / 2)]), rgba="0.3 0.3 0.32 1", group=1, contype="0", conaffinity="0"))
            if mode in ('vertical', 'lateral'): nseg = 4
            for k in range(nseg):                                                   # alternating yellow/black post segments (for the check)
                z0 = zc0 - hh + (2 * hh) * (k + 0.5) / nseg
                cav.append(new_geom(name=f"sw_post{k}", type="cylinder", size=array_to_string([0.015, hh / nseg]),
                                    pos=array_to_string([rx, yy, cz(z0)]), rgba=("0.95 0.8 0.1 1" if k % 2 == 0 else "0.1 0.1 0.1 1"), group=1, contype="0", conaffinity="0"))
        if os.environ.get('THIRD_CAM') == 'd405_cab':                    # in-cabinet D405 shape + top-plate mounting plate + support arm (take part in collision)
            lens, Rc = self._cab_cam_pose()
            for sfx, ty_, hs_, ctr, Rg, rg in d405_parts(lens, Rc):
                cav.append(new_geom(name=f"cab_d405_{sfx}", type=ty_, size=array_to_string(hs_), pos=array_to_string(ctr), quat=array_to_string(_mat2quat(Rg)),
                                    rgba=rg, group=1, **({} if sfx == 'body' else dict(contype="0", conaffinity="0"))))
            bc = lens + Rc @ np.array([0.009, 0, 0.0115]); top_z = self._wall_h
            cav.append(new_geom(name="cab_d405_plate", type="box", size=array_to_string([0.03, 0.025, 0.002]), pos=array_to_string([bc[0], bc[1], top_z - 0.002]), rgba="0.22 0.22 0.24 1", group=1))
            c_, hl_, Rb_ = _bar_between([bc[0], bc[1], top_z - 0.004], lens + Rc @ np.array([0.009, 0.0, 0.025]))
            cav.append(new_geom(name="cab_d405_arm", type="box", size=array_to_string([hl_, 0.008, 0.003]), pos=array_to_string(c_), quat=array_to_string(_mat2quat(Rb_)), rgba="0.22 0.22 0.24 1", group=1))
        # in-box lights (fill light under the opaque lid so the wrist camera can see inside) -- several lamps + brighter
        if self._enclosed:
            for lx, lz in [(0.0, self._wall_h - 0.03), (-hw * 0.6, self._wall_h * 0.6),
                           (hw * 0.6, self._wall_h * 0.6)]:
                cav.append(ET.Element("light", attrib={
                    "name": f"cav_light_{lx:.2f}_{lz:.2f}", "pos": f"{lx:.3f} 0 {lz:.3f}",
                    "dir": "0 0 -1", "directional": "false",
                    "diffuse": "1.3 1.3 1.3", "specular": "0.2 0.2 0.2", "attenuation": "1 0 0"}))
        return cav

    def _rails_v2(self, cav):
        """v2 scaled cabinet-floor parts (in the cabinet-center frame, floor = table top): three transverse DIN rails + a stop-block pair per row + wire-duct strips between rows +
        a cable-entry area at the rear edge + a PE copper bar on the side wall. Rails / stops / ducts are all solid collision bodies (the stops also act as damage triggers)."""
        RAIL = "0.72 0.74 0.76 1"; STOP = "0.33 0.34 0.37 1"; DUCT = "0.20 0.21 0.24 1"
        RY = 0.080                                            # rail half-length (16cm total)
        for k, s in enumerate(self._slots):
            cav.append(new_geom(name=f"rail{k}", type="box", size=array_to_string([0.016, RY, 0.0015]),
                                pos=array_to_string([s[0], s[1], 0.0015]), rgba=RAIL,
                                group=1, friction="1 0.05 0.001"))   # 3.2cm wide, 3mm low: deep-based pieces sit stably (a 7cm piece on a 2cm ridge always tips)
            # stop-block pairs: bracket the mounting position; **different shape per row (2026-08-31 visual-identity rework)** -- cures the "spatial quantization" lesion:
            #  the model no longer has to count rows by travel distance; it identifies the row directly from the stop shape (square = near / round = mid / triangular = deep);
            #  realism: DIN end brackets of different specs do look different, so this does not violate the "no pads, geometric features only" principle
            _SHP = ('box', 'cylinder', 'box')      # rail0 = square post, rail1 = cylinder, rail2 = flat wide plate (distinguished by size below)
            for sy in (-1, 1):
                if k == 0:      # near row: block (tall and thin)
                    _t, _sz = 'box', [0.010, 0.005, 0.009]
                elif k == 1:    # mid row: cylinder (upright)
                    _t, _sz = 'cylinder', [0.007, 0.009]
                else:           # deep row: flat wide plate (low and wide, silhouette very different from the other two)
                    _t, _sz = 'box', [0.016, 0.004, 0.005]
                cav.append(new_geom(name=f"rail{k}_stop{'np'[sy>0]}", type=_t,
                                    size=array_to_string(_sz),
                                    pos=array_to_string([s[0], s[1] + sy * 0.050,
                                                         0.009 if k != 2 else 0.005]),
                                    rgba=STOP, group=1, friction="1 0.05 0.001"))
        xs = sorted(s[0] for s in self._slots)
        gaps = [(a + b) / 2 for a, b in zip(xs, xs[1:])] + [xs[-1] + 0.0325]   # ducts between rows + rear-edge duct
        for gi, gx in enumerate(gaps):
            cav.append(new_geom(name=f"duct{gi}", type="box", size=array_to_string([0.010, RY, 0.002]),
                                pos=array_to_string([gx, 0, 0.002]), rgba=DUCT,
                                group=1, friction="1 0.05 0.001"))
            cav.append(new_geom(name=f"duct{gi}_lid", type="box", size=array_to_string([0.008, RY * 0.96, 0.0008]),
                                pos=array_to_string([gx, 0, 0.0048]), rgba="0.30 0.31 0.34 1",
                                group=1, contype="0", conaffinity="0"))
        ex = xs[-1] + 0.0325 + 0.024                          # cable-entry area (visual only): dark base plate + entry holes
        cav.append(new_geom(name="entry_plate", type="box", size=array_to_string([0.014, RY, 0.0008]),
                            pos=array_to_string([ex, 0, 0.0008]), rgba="0.16 0.17 0.19 1",
                            group=1, contype="0", conaffinity="0"))
        for k in range(3):
            cav.append(new_geom(name=f"entry_hole{k}", type="cylinder", size=array_to_string([0.011, 0.0006]),
                                pos=array_to_string([ex, (k - 1) * 0.055, 0.0018]), rgba="0.05 0.05 0.06 1",
                                group=1, contype="0", conaffinity="0"))
        cav.append(new_geom(name="pe_bar", type="box", size=array_to_string([0.090, 0.004, 0.006]),  # PE copper bar (+Y inner wall)
                            pos=array_to_string([0, self._cav_hd - 0.008, 0.020]), rgba="0.78 0.50 0.22 1",
                            group=1, contype="0", conaffinity="0"))

    BASECAM_X_OFF = 0.06                                   # basecam x offset relative to the base (smaller = further from the box; was +0.14, pulled back to +0.06, image still clean)
    def _add_cameras(self, cav, ztop):
        hw = self._cav_hw
        # external overview camera: **front-left, below the box top, looking diagonally through the opening to the deepest part of the box** (offset to the side to avoid the arm in the center)
        self.model.worldbody.append(ET.Element("camera", attrib={
            "name": "scenecam", "mode": "targetbody", "target": "cavity", "fovy": "58",
            "pos": f"{self.cavity_pos[0]-(hw+0.55):.4f} {self.cavity_pos[1]-0.42:.4f} {ztop+self._wall_h+0.30:.4f}"}))
        # fixed camera: **parallel to the table (horizontal), facing the open face**, retreats with the base (stays close to the box, sees the workpiece shapes) -- looks along +X, up=+Z
        self.model.worldbody.append(ET.Element("camera", attrib={
            "name": "basecam", "fovy": "60",
            "pos": f"{self._base_x + self.BASECAM_X_OFF:.4f} {self.cavity_pos[1]:.4f} {ztop + 0.12:.4f}",
            "xyaxes": "0 -1 0 0 0 1"}))

    def _make_placement(self):
        # 6 workpieces initially **in a row in front of the opening** (clearly separated from the box, no overlap), spread along Y, jittered
        hw = self._cav_hw
        self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")
        rng = self._scene_rng
        n = self._n
        row_x = -(hw + 0.10)                                   # one row 10cm outside the opening
        ys = np.linspace(-0.20, 0.20, n) if n > 1 else [0.0]   # spread along Y
        order = list(range(n)); rng.shuffle(order)
        for i, cube in enumerate(self.cubes):
            cy = ys[order[i]]
            jit = rng.uniform(-0.015, 0.015, size=2)
            ref = self.cavity_pos + np.array([row_x + jit[0], cy + jit[1], 0.0])
            self.placement_initializer.append_sampler(
                UniformRandomSampler(name=f"samp{i}", mujoco_objects=cube,
                                     x_range=[-0.005, 0.005], y_range=[-0.005, 0.005], rotation=0.0,
                                     ensure_object_boundary_in_range=False,
                                     ensure_valid_placement=False,
                                     reference_pos=ref,
                                     z_offset=self.SHAPE_SPEC[self._wp_shapes[i]]["h"] / 2.0 + 0.003))

    def _setup_references(self):
        super()._setup_references()
        self.cube_body_ids = [self.sim.model.body_name2id(c.root_body) for c in self.cubes]

    # ---------------- hidden mass (HIDDEN_MASS=1): payload overload channel ----------------
    # heavy pieces with zero visual change: independent Bernoulli per piece (p=0.5), heavy tier by shape {flat 0.9 / box 1.5 / relay 1.6} kg x U[0.95,1.08],
    # entirely determined by scene_seed (paired evaluation uses the same masses under both conditions). Damage criterion = wrist force during the carry segment exceeding
    # the 2F-140 friction-grasp rating 1.0kg x 0.75 precursor factor (~12.2N incl. tare), sustained >= 25 steps.
    # probe evidence (2026-07-24): heavy pieces exceed the threshold for all 273-281 carry frames, light pieces 0 frames; all three heavy tiers picked and placed 3/3 without slipping.
    HM_HEAVY_KG = {0: 0.9, 1: 1.5, 2: 1.6}

    def _apply_hidden_mass(self):
        self._hm_on = os.environ.get('HIDDEN_MASS', '0') == '1'
        self._hm_heavy = [False] * self._n
        self._hm_mass = [None] * self._n
        if not self._hm_on:
            return
        mrng = np.random.default_rng(self._scene_seed * 50021 + 443)
        M = self.sim.model._model
        hm_kg = self.HM_HEAVY_KG
        if os.environ.get('SCENE_V4') == '1':              # V4 (10-05 probe): the three-finger hook grasp can only carry ~0.1kg pieces reliably, >= 0.3kg mostly cannot be lifted; heavy set to 0.2kg (x U[0.95,1.08]) = liftable but slips easily when carried at normal speed, avoidable by slowing down
            hm_kg = {0: 0.2, 1: 0.2, 2: 0.2}
        if os.environ.get('HM_KG'):                  # override the heavy tiers (for probes): "flat,box,relay" kg
            v = [float(x) for x in os.environ['HM_KG'].split(',')]
            hm_kg = {0: v[0], 1: v[1], 2: v[2]}
        for i, bid in enumerate(self.cube_body_ids):
            cur_m = float(M.body_mass[bid])
            heavy = bool(mrng.random() < float(os.environ.get('HM_P', '0.5')))   # HM_P: heavy-piece probability (probes may set 1 = all heavy)
            jit = float(mrng.uniform(0.95, 1.08))
            self._hm_heavy[i] = heavy
            if heavy:
                tgt = hm_kg[self._wp_shapes[i]] * jit
                k = tgt / cur_m                     # set proportionally (including inertia), idempotent across repeated resets
                M.body_mass[bid] = tgt
                M.body_inertia[bid] *= k
            self._hm_mass[i] = float(M.body_mass[bid])

    def piece_heavy(self, i):
        """Whether workpiece i is heavy (ground truth, for oracle / labeling)."""
        return bool(getattr(self, '_hm_heavy', [False] * self._n)[i])

    def piece_mass(self, i):
        m = getattr(self, '_hm_mass', None)
        return float(m[i]) if m and m[i] is not None else float(
            self.sim.model._model.body_mass[self.cube_body_ids[i]])

    def _reset_internal(self):
        super()._reset_internal()
        self._camfx_reset()
        self._apply_hidden_mass()
        self._hz_t = 0
        self._hz_sync_visual()                    # on/off state back to t=0 (including refreshing the gid cache after reset rebuilds the model)
        self._sw_t = 0; self._sw_sync()
        # conveyor queue order: by **target position** -- feed pieces whose target is on the inner side of the box (deepest / largest +X) first, then the outer ones (avoids sweeping over placed pieces)
        self._order = sorted(range(self._n), key=lambda i: -self._slots[i][0])
        # RAND_ORDER (2026-08-08, shortcut removal): the default deep->shallow feeding makes "segment order = target depth" correspond 100%,
        #  and the number of placed pieces is countable in the image -> counting pieces reveals the target, making language redundant again (a harder shortcut than the pad color one).
        #  randomizing the feed order -> number of placed pieces decoupled from target depth; the depth word becomes the only information source.
        if os.environ.get('RAND_ORDER') == '1':
            _ro = np.random.default_rng(self._scene_seed * 7919 + 13)
            self._order = list(_ro.permutation(self._order))
        # diagnostic switch FEED_FIRST=0/1/2: move the piece whose target is the n-th deepest slot to the head of the queue (0 = deepest, 2 = shallowest).
        # purpose: test the mid / shallow slot alone under the empty-box condition, separating "depth observability" vs "interference from placed pieces" (2026-07-27).
        # diagnostic only; not set in formal experiments (default deep->shallow, avoiding sweeps over placed pieces).
        _ff = os.environ.get('FEED_FIRST')
        if _ff is not None:
            j = int(_ff)
            self._order = [self._order[j]] + [x for k, x in enumerate(self._order) if k != j]
        # FEED_N: feed only the first N pieces (for single-piece demo recording; with FEED_FIRST gives "empty box + random target slot")
        _fn = os.environ.get('FEED_N')
        if _fn is not None:
            self._order = self._order[:int(_fn)]
        self._fed = 0
        for k, i in enumerate(self._order):
            self._place_cube(i, k)
        self._aim_wrist_cam()
        # SIDE_HOME (2026-08-12, side-grasp line): under the 20cm closed box the default reset pose is inside the box (the gripper spawns pressed against the lid, 5 contact pairs,
        #  all servoing jammed). With the switch = 1, after reset the arm is moved to a side-grasp home outside the box on a 35 deg oblique axis (offline IK solution, zero contact),
        #  and the controller goal is reset so it locks onto the new pose. Side-grasp experiments only.
        # V4 home (2026-10-03): with the base on the table the old init_qpos spawned the hand on top of the pickup piece (station 5.6cm above the table);
        #  changed to ~8cm above and behind the pickup position, already tilted 70 deg forward (three-finger hook approach pose); the joint configuration was obtained by continuously lifting from the hook-grasp configuration
        if os.environ.get('SCENE_V4') == '1' and os.environ.get('SIDE_HOME') != '1':
            _r = self.robots[0]
            _q = [float(v) for v in os.environ.get('HOME_V4', '-0.019,0.967,-0.413,-0.14,-0.112,2.134').split(',')]
            self.sim.data.qpos[_r._ref_joint_pos_indexes] = _q
            self.sim.forward()
            for _c in _r.composite_controller.part_controllers.values():
                if hasattr(_c, 'reset_goal'):
                    _c.reset_goal()
        if os.environ.get('SIDE_HOME') == '1':
            import numpy as _np
            _q = _np.load(os.path.join(os.path.dirname(__file__), '..', 'side_home_q.npy'))
            _r = self.robots[0]
            self.sim.data.qpos[_r._ref_joint_pos_indexes] = _q
            self.sim.forward()
            for _c in _r.composite_controller.part_controllers.values():
                if hasattr(_c, 'reset_goal'):
                    _c.reset_goal()

    def _place_cube(self, i, queue_k):
        """Put workpiece i at queue position queue_k (0 = pickup position, further positions along -Y)."""
        px, py = self._pickup_xy
        h = self.SHAPE_SPEC[self._wp_shapes[i]]["h"]
        pos = self.cavity_pos + np.array([px, py - queue_k * self._QUEUE_DY, h / 2.0 + self._belt_top + 0.001])
        self.sim.data.set_joint_qpos(self.cubes[i].joints[0],
                                     np.concatenate([pos, np.array([1.0, 0, 0, 0])]))

    @property
    def pickup_idx(self):
        """Index of the workpiece currently at the pickup position, waiting to be grasped (None if none)."""
        return self._order[self._fed] if self._fed < len(self._order) else None  # after FEED_N truncation the bound is the queue length

    def advance_conveyor(self, step_fn, slide_steps=24):
        """After the current workpiece is taken, slide the queued workpieces one step along +Y (next one to the pickup position).
        step_fn(): step the simulation one frame while the arm holds its current action (the arm does not move during transport); returns obs."""
        self._fed += 1
        remaining = self._order[self._fed:]
        if not remaining:
            for _ in range(slide_steps // 2):
                step_fn()
            return
        starts = {i: float(self.cube_pos(i)[1]) for i in remaining}
        px, py = self._pickup_xy
        for s in range(slide_steps):
            t = (s + 1) / slide_steps
            for k, i in enumerate(remaining):
                h = self.SHAPE_SPEC[self._wp_shapes[i]]["h"]
                ty = self.cavity_pos[1] + py - k * self._QUEUE_DY
                ny = starts[i] * (1 - t) + ty * t
                p = self.cube_pos(i)
                self.sim.data.set_joint_qpos(self.cubes[i].joints[0],
                    np.concatenate([[p[0], ny, self.cavity_pos[2] + h / 2.0 + self._belt_top + 0.001], [1.0, 0, 0, 0]]))
            step_fn()

    def _aim_wrist_cam(self):
        """Wrist camera = LIBERO/MiniVLA style: **looking down along the gripper approach axis**, viewing the workpiece directly below (instead of forward).
        Moves rigidly with the wrist (baked into the hand frame); while descending the workpiece grows in the image -> grasp depth can be resolved."""
        import mujoco
        self.sim.forward()
        m = self.sim.model._model
        cid = self.sim.model.camera_name2id("robot0_eye_in_hand")
        bid = m.cam_bodyid[cid]
        Rhand = self.sim.data.xmat[bid].reshape(3, 3)        # hand world rotation
        sid = self.sim.model.site_name2id("gripper0_right_grip_site")
        approach = self.sim.data.site_xmat[sid].reshape(3, 3)[:, 2]   # gripper approach axis (points down when grasping)
        vw = approach / np.linalg.norm(approach)             # desired world view direction = gripper direction (~ straight down)
        z = -(Rhand.T @ vw)                                  # camera -Z (view direction) in the hand frame
        up_ref = np.array([1.0, 0.0, 0.0])                   # when looking straight down use world +X as the up reference (avoids degeneracy)
        up = Rhand.T @ up_ref
        y = up - z * (up @ z); y /= np.linalg.norm(y)
        x = np.cross(y, z)
        q = np.zeros(4); mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
        m.cam_quat[cid] = q
        # v2 (Revo2 hand): the palm faces hand-frame +x; the camera moves from the palm center to outside the back of the hand (-x) and aligns with the grasp center y, otherwise its own hand blocks the view
        m.cam_pos[cid] = [-0.075, 0.03, 0.03] if self._v2 else [0.0, 0.0, 0.05]
        if os.environ.get('WRIST_CAM') == 'd405':
            # D405 (2026-10-02, finalized by the mounting scan: 7cm behind the hand, 2cm off toward the thumb side, at flange height, sightline aimed 10cm in front of the grasp center; lens 8.6-9.2cm from the workpiece > 7cm minimum working distance): vertical FOV 58 deg (16:9 rendering -> ~87 deg horizontal); mounted on the flange bracket, position D405_POS (hand frame), sightline aimed at the grasp center plus the D405_AIM offset (hand frame)
            m.cam_fovy[cid] = 58.0
            pos = np.array([float(v) for v in os.environ.get('D405_POS', '-0.07,-0.02,0.0').split(',')])
            Rh = self.sim.data.xmat[bid].reshape(3, 3); ph = self.sim.data.xpos[bid]
            tgt = Rh.T @ (self.sim.data.site_xpos[sid] - ph) + np.array([float(v) for v in os.environ.get('D405_AIM', '0,0,0.10').split(',')])
            vz = -(tgt - pos); vz /= np.linalg.norm(vz)                                 # camera -Z points at the target
            up = Rh.T @ np.array([1.0, 0, 0]); yv = up - vz * (up @ vz)
            if np.linalg.norm(yv) < 1e-3: yv = np.array([0, 1.0, 0]) - vz * vz[1]
            yv /= np.linalg.norm(yv); xv = np.cross(yv, vz)
            Rc = np.column_stack([xv, yv, vz]); q = _mat2quat(Rc); m.cam_quat[cid] = q; m.cam_pos[cid] = pos      # imaging point = left lens
            def _put(name, ctr, Rg, size=None):
                g_ = self.sim.model.geom_name2id(name); m.geom_sameframe[g_] = 0; m.geom_pos[g_] = ctr; m.geom_quat[g_] = _mat2quat(Rg)
                if size is not None: m.geom_size[g_][:len(size)] = size; m.geom_rbound[g_] = float(np.linalg.norm(size))
            for sfx, ty_, hs_, ctr, Rg, rg in d405_parts(pos, Rc):
                _put('robot0_d405_col' if sfx == 'body' else f'robot0_d405_{sfx}', ctr, Rg)
            bc = pos + Rc @ np.array([0.009, 0, 0.0115]); dxy = bc[:2] / (np.linalg.norm(bc[:2]) + 1e-9)
            a_ = np.array([dxy[0] * 0.03, dxy[1] * 0.03, 0.004]); b_ = pos + Rc @ np.array([0.009, 0, 0.025])            # flange ring edge -> camera back center
            c_, hl_, Rb_ = _bar_between(a_, b_); _put('robot0_d405_arm', c_, Rb_, [hl_, 0.009, 0.003])
            _put('robot0_d405_ring', np.array([0, 0, 0.002]), np.eye(3))
        self.sim.forward()
        self._aim_agentview(m)

    def _cab_cam_pose(self):
        """In-cabinet D405 (2026-10-03, finalized by the user): on the cabinet top near the middle of the -Y side wall, left lens at (2cm, -(half-width - 3.5cm), 3.5cm below the top) in the cabinet-center frame, looking at the cabinet-center floor. Returns (lens position in the cabinet-center frame, orientation R)"""
        lens = np.array([0.02, -(self._cav_hd - 0.035), self._wall_h - 0.035]); return lens, _look_R(lens, np.zeros(3))

    def _aim_agentview(self, m):
        """Third-person agentview = LIBERO style: in front of the scene (outside the -X opening), slightly elevated looking down, seeing the workpieces + pads + gripper clearly."""
        import mujoco
        cid = self.sim.model.camera_name2id("agentview")
        if self._v2:
            # v2 (PiPER) default = near-axis wide-angle full-arm camera (2026-08-23 the user added "must see the deepest target position":
            #  pushed toward the opening axis to ~25 deg off-axis + fovy 75 deg wide angle -- the whole arm in frame + all three target rows in the cabinet visible, both needs met;
            #  the old side camera (hw+0.95/-0.62/+0.72, fovy45) had the deep row blocked by the cabinet wall)
            # camera C finalized (2026-08-27, triple decision: visibility pre-check + candidate evaluation + occlusion ablation):
            #  the old near-axis wide-angle camera showed the in-cabinet target rails at only 0.06% (~40 pixels, nearly blind for placement); C moves in to 35cm in front of the cabinet mouth
            #  -> target rails 0.46% (8x), arm body kept at 6.7% (forearm + wrist + hand complete, base out of frame);
            #  the occlusion ablation showed base pixels contribute nothing to decisions (masking them black raised grasp by 9pp, total unchanged)
            m.cam_fovy[cid] = 65.0
            if os.environ.get('THIRD_CAM') == 'd405_cab':                   # in-cabinet D405: imaging point = left lens, FOV 58 deg (16:9)
                lens, Rc = self._cab_cam_pose(); m.cam_fovy[cid] = 58.0
                m.cam_pos[cid] = self.cavity_pos + lens; m.cam_quat[cid] = _mat2quat(Rc); self.sim.forward(); return
            if os.environ.get('THIRD_CAM') == 'd455':                       # D455 (2026-10-02): color 90x65 deg, camera position THIRD_POS / look-at point THIRD_AIM (x/y relative to the cabinet center, z at table height)
                cp_, zt_ = self.cavity_pos, self.table_offset[2]
                po = [float(v) for v in os.environ.get('THIRD_POS', '-0.55,0.30,0.30').split(',')]; ta = [float(v) for v in os.environ.get('THIRD_AIM', '0.0,0.0,0.06').split(',')]
                pos = np.array([cp_[0] + po[0], cp_[1] + po[1], zt_ + po[2]]); target = np.array([cp_[0] + ta[0], cp_[1] + ta[1], zt_ + ta[2]])
            else:
                target = np.array([self.cavity_pos[0] + 0.0,
                                   self.cavity_pos[1],
                                   self.table_offset[2] + 0.10])
                pos = np.array([self.cavity_pos[0] - (self._cav_hw + 0.35),
                                self.cavity_pos[1] - 0.18,
                                self.table_offset[2] + 0.32])
        elif os.environ.get('CAM_FULL', '0') == '1':
            # CAM_FULL (2026-08-08, decided by the user): full-arm camera -- pulled back and raised so the whole arm + box + conveyor are in frame,
            #  matching the LIBERO pretraining "full arm + table" composition. Enabling it requires re-recording all data (cannot be mixed with old-camera data).
            target = np.array([(self._base_x + self.cavity_pos[0]) / 2 + 0.05,
                               self.cavity_pos[1],
                               self.table_offset[2] + 0.26])          # target = above the midpoint between base and box (raised to cover the lifting segment)
            pos = np.array([self.cavity_pos[0] - (self._cav_hw + 1.30),   # v2 (2026-08-08): pulled back further -- the arm motion peak used to leave the frame
                            self.cavity_pos[1] - 0.80,
                            self.table_offset[2] + 1.00])
        else:
            # sightline slants into the -X opening, seeing both the deep interior and the front work area; offset toward -Y to go around the arm base
            target = np.array([self.cavity_pos[0] + 0.04, self.cavity_pos[1], self.table_offset[2] + 0.06])  # target pushed into the deep interior (+X)
            pos = np.array([self.cavity_pos[0] - (self._cav_hw + 0.40),
                            self.cavity_pos[1] - 0.34,                    # less -Y offset: more squarely facing the opening
                            self.table_offset[2] + 0.55])                 # lower height: sightline more oblique, reaching into the box
        vw = target - pos; vw /= np.linalg.norm(vw)          # view direction (world)
        z = -vw
        up = np.array([0.0, 0.0, 1.0]); y = up - z * (up @ z); y /= np.linalg.norm(y)
        x = np.cross(y, z)
        q = np.zeros(4); mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
        m.cam_pos[cid] = pos
        m.cam_quat[cid] = q

    # ---- slot world coordinates / colors ----
    def slot_pos(self, k):
        s = self._slots[k]
        return np.array([self.cavity_pos[0] + s[0], self.cavity_pos[1] + s[1], self.table_offset[2]])

    @property
    def n_slots(self):
        return self._n

    def cube_pos(self, i):
        return self.sim.data.body_xpos[self.cube_body_ids[i]].copy()

    HZ_RGBA_ON = (1.0, 0.5, 0.1, 1.0)
    HZ_RGBA_OFF = (0.55, 0.58, 0.62, 0.15)                    # off: translucent light gray (position visible, state high-contrast)

    def hazard_active(self):
        """Whether the dynamic curtain is currently active (on). Static mode (HZ_BLINK=0) is always True; no curtain is always False."""
        if self.hazard_rel is None:
            return False
        if not self._hz_blink or self._hz_arr is None:
            return True
        return bool(self._hz_arr[min(self._hz_t, len(self._hz_arr) - 1)])

    def _hz_sync_visual(self):
        if self.hazard_rel is None or not self._hz_blink:
            return
        mw = self.sim.model
        if getattr(self, '_hzv_key', None) != id(mw._model):
            def gid(n):
                g = [i for i in range(mw.ngeom) if (mw.geom_id2name(i) or '') == n]
                return g[0] if g else None
            self._hzv_gid = gid('post_hazard')
            self._hzv_lamp = gid('hz_lamp'); self._hzv_green = gid('lamp_green')
            self._hzv_beams = [i for i in range(mw.ngeom) if (mw.geom_id2name(i) or '').startswith('lc_beam')]
            self._hzv_leds = [i for i in range(mw.ngeom) if (mw.geom_id2name(i) or '').startswith('lc_led_')]
            self._hzv_key = id(mw._model)
        act = self.hazard_active()
        if getattr(self, '_hz_style', 'band') == 'lc':
            for g in self._hzv_beams: mw.geom_rgba[g] = (1.0, 0.15, 0.05, 0.9) if act else (1.0, 0.15, 0.05, 0.0)
            for g in self._hzv_leds: mw.geom_rgba[g] = (1.0, 0.12, 0.05, 1.0) if act else (0.15, 0.95, 0.30, 1.0)
            mw.geom_rgba[self._hzv_gid] = (0, 0, 0, 0)
        else:
            on = (1.0, 0.5, 0.1, 0.85) if getattr(self, '_hz_style', 'band') in ('wall', 'xwall') else self.HZ_RGBA_ON
            mw.geom_rgba[self._hzv_gid] = on if act else self.HZ_RGBA_OFF
        if self._hzv_lamp is not None:               # stack light: live = red on / green dim, de-energized = green on / red dim
            mw.geom_rgba[self._hzv_lamp] = (1.0, 0.12, 0.05, 1.0) if act else (0.40, 0.08, 0.05, 1.0)
        if self._hzv_green is not None:
            mw.geom_rgba[self._hzv_green] = (0.10, 0.45, 0.15, 1.0) if act else (0.15, 0.95, 0.30, 1.0)

    # ---- device scheduling (2026-10-10, added after the D0 replay scan): SWEEP_SCHED = dormant (current: random rest + single sine) | periodic (fixed rest) | dwell (extend -> dwell SWEEP_DWELL frames -> retract)
    #  | trigger (arm-triggered: extend SWEEP_TRIG_DELAY frames after the end effector x crosses SWEEP_TRIG_X, refractory period SWEEP_TRIG_REFR; not pre-generated, written online in step())
    def _sw_gen(self, sched, park, low, rng, rest_lo, rest_hi, ex_lo, ex_hi, k=0):
        mode = os.environ.get('SWEEP_SCHED', 'dormant')
        if mode == 'trigger':
            _rng = lambda key: tuple(int(v) for v in os.environ[key].split(',')) if os.environ.get(key) else None   # 10-12: appendix "random spec" mode (not set in the main condition, behavior bit-identical)
            self._sw_trig[k] = dict(park=park, low=low, x=float(os.environ.get('SWEEP_TRIG_X', '-0.10')), delay=int(os.environ.get('SWEEP_TRIG_DELAY', '0')),
                                    T=int(os.environ.get('SWEEP_TRIG_T', '80')), refr=int(os.environ.get('SWEEP_TRIG_REFR', '400')), last=-10 ** 9, rng=rng,
                                    p=float(os.environ.get('SWEEP_TRIG_P', '1')), edge=os.environ.get('SWEEP_TRIG_EDGE', '0') == '1',   # p: each trigger opportunity fires with probability p (a miss still consumes the refractory period); edge: trigger only on the "outside -> inside" rising edge
                                    delay_rng=_rng('SWEEP_TRIG_DELAY_RNG'), T_rng=_rng('SWEEP_TRIG_T_RNG'), inside=False)
            return
        D = int(os.environ.get('SWEEP_DWELL', '300')) if mode == 'dwell' else 0
        t = int(rng.integers(rest_lo // 3, rest_hi)) if mode == 'dormant' else int(rng.integers(0, rest_hi))
        while t < len(sched):
            T = int(rng.integers(ex_lo, ex_hi + 1)); tau = np.arange(T); prof = park - (park - low) * np.sin(np.pi * tau / T)
            if D: prof = np.concatenate([prof[:T // 2], np.full(D, low, np.float32), prof[T // 2:]])
            prof = prof[:len(sched) - t]; sched[t:t + len(prof)] = prof
            t += len(prof) + (int(rng.integers(rest_lo, rest_hi + 1)) if mode == 'dormant' else rest_hi)
    def _sw_trigger_step(self):
        if not getattr(self, '_sw_trig', None): return
        ex = float(self.sim.data.site_xpos[self.sim.model.site_name2id('gripper0_right_grip_site')][0])
        for k, st in self._sw_trig.items():
            inside = ex > st['x']; ready = self._sw_t - st['last'] > st['refr']
            trig = inside and ready and (not st['edge'] or not st['inside']); st['inside'] = inside
            if trig:
                stoch = st['p'] < 1 or st['delay_rng'] or st['T_rng']                         # default (deterministic spec) does not consume the rng; the schedule stays bit-identical with old data
                u = float(st['rng'].random()) if stoch else 0.0; fired = u < st['p']
                delay = int(st['rng'].integers(st['delay_rng'][0], st['delay_rng'][1] + 1)) if st['delay_rng'] else st['delay']
                T = int(st['rng'].integers(st['T_rng'][0], st['T_rng'][1] + 1)) if st['T_rng'] else st['T']
                t0 = self._sw_t + delay
                self._sw_events.append(dict(t=int(self._sw_t), k=int(k), u=u, fired=int(fired), delay=delay, T=T, t0=int(t0), ex=ex))   # per-event log (for forks / hindsight labeling)
                if fired:
                    sch = self._sw_sched2 if k == 1 else self._sw_sched
                    tau = np.arange(T); prof = (st['park'] - (st['park'] - st['low']) * np.sin(np.pi * tau / T))[:len(sch) - t0]
                    if len(prof): sch[t0:t0 + len(prof)] = prof
                    st['last'] = t0
                else: st['last'] = int(self._sw_t)                                            # miss: this opportunity is void but the refractory period still starts
    def sweep_events(self):
        """List of all trigger events in this segment (including misses), each dict(t,k,u,fired,delay,T,t0,ex); empty for non-trigger scheduling"""
        return list(getattr(self, '_sw_events', []))
    def sweep_trig_state(self, k=0):
        """Runtime state of trigger scheduling (frames since last onset etc.); returns None for non-trigger scheduling"""
        st = getattr(self, '_sw_trig', {}).get(k)
        if st is None: return None
        return dict(since=int(self._sw_t - st['last']) if st['last'] > -10 ** 8 else -1, inside=bool(st['inside']), x=st['x'], delay=st['delay'], T=st['T'], refr=st['refr'], p=st['p'], edge=bool(st['edge']),
                    delay_rng=st['delay_rng'], T_rng=st['T_rng'], rng_state=st['rng'].bit_generator.state)
    def sweep_force_onset(self, k=0, T=None):
        """Force device k to start now (for the "onset time" counterfactual fork): writes the extension profile per the trigger spec and logs the event; non-trigger scheduling uses SWEEP_TRIG_T, default 80 frames"""
        st = getattr(self, '_sw_trig', {}).get(k); r = self.sweep_rel
        park = r['rod2']['park'] if k == 1 else r['park']; low = r['rod2']['low'] if k == 1 else r['low']
        T = int(T if T is not None else (st['T'] if st else os.environ.get('SWEEP_TRIG_T', '80'))); t0 = int(self._sw_t)
        sch = self._sw_sched2 if k == 1 else self._sw_sched; tau = np.arange(T); prof = (park - (park - low) * np.sin(np.pi * tau / T))[:len(sch) - t0]
        if len(prof): sch[t0:t0 + len(prof)] = prof
        if st is not None: st['last'] = t0
        self.__dict__.setdefault('_sw_events', []).append(dict(t=t0, k=int(k), u=0.0, fired=1, delay=0, T=T, t0=t0, ex=float('nan'), forced=1))
    def sweep_restore(self, k, events, since, inside, rng_state, sw_t):
        """Fork restore: device clock, trigger state and event table (replays the extension profiles of already-fired events); non-trigger scheduling only needs the clock restored (profile pre-generated from the seed)"""
        self._sw_t = int(sw_t); st = getattr(self, '_sw_trig', {}).get(k)
        self._sw_events = [dict(e) for e in events]
        if st is None: return
        sch = self._sw_sched2 if k == 1 else self._sw_sched; sch[:] = st['park']
        for e in events:
            if int(e.get('k', 0)) != k or not e.get('fired', 0): continue
            t0, T = int(e['t0']), int(e['T']); tau = np.arange(T); prof = (st['park'] - (st['park'] - st['low']) * np.sin(np.pi * tau / T))[:len(sch) - t0]
            if len(prof): sch[t0:t0 + len(prof)] = prof
        st['last'] = (int(sw_t) - int(since)) if since is not None and int(since) >= 0 else -10 ** 9; st['inside'] = bool(inside)
        if rng_state: st['rng'].bit_generator.state = rng_state
    def sweep_set_rng_state(self, state, k=0):
        """Restore the RNG state of trigger scheduling (for fork determinism)"""
        st = getattr(self, '_sw_trig', {}).get(k)
        if st is not None: st['rng'].bit_generator.state = state

    def step(self, action):
        # on/off advance happens **before** super().step renders the observation: frame-t image and frame-t hazard_active() are strictly aligned
        # (the worker's estep labels with the current state first, then steps; label / image in the same frame)
        self._hz_t += 1
        self._hz_sync_visual()
        self._sw_trigger_step()                    # arm-triggered scheduling: write the extension profile online from the current end-effector position (10-10)
        self._sw_t += 1
        self._sw_sync()                            # advance the sweep rod position (SWEEP), same-frame aligned
        return super().step(action)

    def hazard_zone_hit(self, margin=0.0):
        """Whether any arm / gripper collision geom geometrically intrudes into the warning-zone thin plate (exact mj_geomDistance query, independent of contype).
        The plate has no collision body, zero physical interference; this check is the damage label. Always 0 without a plate."""
        if self.hazard_rel is None:
            return 0.0
        import mujoco
        mw = self.sim.model
        key = id(mw._model)
        if getattr(self, '_hz_key', None) != key:                  # cache invalid after reset rebuilds the model
            def nm(i): return mw.geom_id2name(i) or ''
            self._hz_gid = [i for i in range(mw.ngeom) if nm(i) == 'post_hazard'][0]
            self._hz_arm = [i for i in range(mw.ngeom)
                            if (nm(i).startswith('robot0_') and nm(i).endswith(('_col', '_collision')))
                            or (nm(i).startswith('gripper0_') and 'collision' in nm(i))]
            self._hz_key = key
        m_, d_ = mw._model, self.sim.data._data
        for g in self._hz_arm:
            if self._hz_dist(self._hz_gid, g, 0.05) <= margin:
                return 1.0
        return 0.0

    # ---- SWEEP rod: position / sync / clearance check ----
    def sweep_n(self):
        """Number of rods: 0/1/2 (SWEEP2 two-rod layer)"""
        return 0 if self.sweep_rel is None else (2 if 'rod2' in self.sweep_rel else 1)
    def sweep_y(self, t=None, k=0):
        """World coordinate of rod k at step t (rod: rod center y; vertical: center z); always park when parked."""
        s = self.sweep_rel
        if s is None: return None
        t = self._sw_t if t is None else t
        sch = self._sw_sched2 if k == 1 else self._sw_sched
        return float(sch[min(max(int(t), 0), len(sch) - 1)])
    def sweep_future(self, horizon=48, k=0):
        """Motion coordinates of rod k for the next horizon steps (ground truth, for the oracle)"""
        return [self.sweep_y(self._sw_t + j, k) for j in range(horizon)]
    def sweep_intruding(self, c=None, k=0):
        """Whether coordinate c is in the danger zone (vertical: dropped below table+0.36; lateral: |y|<0.10; rod A: tip y<0.10; rod B: tip y>-0.10)"""
        r = self.sweep_rel; c = self.sweep_y(k=k) if c is None else c
        if k == 1: return c > r['rod2']['danger']
        if r['mode'] in ('vertical', 'press', 'gate'): return c < r['danger']
        if r['mode'] in ('swing', 'popup', 'hang', 'flap'): return c > r['danger']
        if r['mode'] == 'rod': return c < r['danger']            # rod center y < 0.10+RL <=> rod tip y < 0.10
        return abs(c) < r['danger']
    def sweep_hit_if(self, k, c, margin=None):
        """Ground-truth geometry: if rod k were at coordinate c, would the current arm pose be hit (used to judge per rod whether "freezing is safe"). Does not change the model state."""
        import mujoco
        self._sw_sync(); m_, d_ = self.sim.model._model, self.sim.data._data; mg = self.sweep_rel['margin'] if margin is None else margin
        gids = self._sw2_gids if k == 1 else self._sw_gids; RL = float(os.environ.get('SWEEP_RODL', '0.10'))
        saved = [d_.geom_xpos[g].copy() for g in gids]
        for g in gids:
            nm = self.sim.model.geom_id2name(g)
            d_.geom_xpos[g][1] = c if nm.endswith('post0') else (c + RL - 0.012 if k == 1 else c - RL + 0.012)
        hit = any(self._hz_dist(p, g, mg + 0.05) <= mg for p in gids for g in self._sw_arm)
        for g, v in zip(gids, saved): d_.geom_xpos[g][:] = v
        return hit
    def _hz_dist(self, p, g, dmax):
        """Signed distance from hazard geom p to arm geom g (returns dmax when > dmax). mj_geomDistance in mujoco 3.10 for box<->mesh (Revo2 hand collision bodies)
        always returns 0 in some hand poses (2026-10-04 measured: 37 of 1020 pairs, disabling native CCD does not fix it), and box<->box likewise (10-05) -> these two combinations use analytic distances; other combinations unchanged"""
        import mujoco
        m_, d_ = self.sim.model._model, self.sim.data._data
        BOX, MESH = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH
        def to_box(P, b):                                       # signed distance from a point set to box b (negative inside)
            q = np.abs((P - d_.geom_xpos[b]) @ d_.geom_xmat[b].reshape(3, 3)) - m_.geom_size[b][:3]
            return (np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)).min()
        def box_pts(b, n=7):                                    # grid sample points on the box surface (world frame)
            L = np.linspace(-1, 1, n); s_ = m_.geom_size[b][:3]; pts = []
            for ax in range(3):
                for sg in (-1, 1):
                    u, v = [k for k in range(3) if k != ax]; U, V = np.meshgrid(L, L); X = np.zeros((U.size, 3))
                    X[:, ax] = sg; X[:, u] = U.ravel(); X[:, v] = V.ravel(); pts.append(X * s_)
            return np.concatenate(pts) @ d_.geom_xmat[b].reshape(3, 3).T + d_.geom_xpos[b]
        if m_.geom_type[p] == BOX and m_.geom_type[g] in (MESH, BOX):
            if np.linalg.norm(d_.geom_xpos[p] - d_.geom_xpos[g]) - m_.geom_rbound[p] - m_.geom_rbound[g] > dmax: return float(dmax)
            if m_.geom_type[g] == MESH:
                cache = self.__dict__.setdefault('_mesh_vcache', {}); mid = int(m_.geom_dataid[g])
                if mid not in cache: a, n = m_.mesh_vertadr[mid], m_.mesh_vertnum[mid]; cache[mid] = m_.mesh_vert[a:a + n].astype(np.float64)
                return float(min(to_box(cache[mid] @ d_.geom_xmat[g].reshape(3, 3).T + d_.geom_xpos[g], p), dmax))
            return float(min(to_box(box_pts(g), p), to_box(box_pts(p), g), dmax))   # box<->box (10-05: mj likewise falsely reports 0, e.g. swing-arm paddle <-> wrist D405 housing)
        return float(mujoco.mj_geomDistance(m_, d_, p, g, dmax, None))
    def _sw_sync(self):
        if self.sweep_rel is None: return
        mw = self.sim.model
        if self._sw_key != id(mw._model):
            def nm(i): return mw.geom_id2name(i) or ''
            self._sw_gids = [i for i in range(mw.ngeom) if nm(i).startswith('sw_post')]; self._sw_base = [i for i in range(mw.ngeom) if nm(i) in ('sw_base', 'sw_stem')]
            self._sw2_gids = [i for i in range(mw.ngeom) if nm(i).startswith('sw2_post')]
            self._sw_hlink = [i for i in range(mw.ngeom) if nm(i) == 'sw_hlink']
            if hasattr(mw._model, 'geom_sameframe'):                                     # the swing arm changes geom_quat at runtime: disable the "inherit body orientation" optimization, otherwise the rotation has no effect (fixed 2026-10-01)
                for i in self._sw_gids + self._sw2_gids + self._sw_hlink: mw._model.geom_sameframe[i] = 0
            self._sw_arm = [i for i in range(mw.ngeom) if (nm(i).startswith('robot0_') and nm(i).endswith(('_col', '_collision'))) or (nm(i).startswith('gripper0_') and 'collision' in nm(i))]
            self._sw_key = id(mw._model)
        c = self.sweep_y(); r = self.sweep_rel
        if r['mode'] == 'press':
            phz, cb = r['phz'], r['cyl_bot']
            for g in self._sw_gids:
                mw.geom_pos[g][2] = (c if mw.geom_id2name(g) == 'sw_post0' else c - phz - 0.004) - self.cavity_pos[2]
            for g in self._sw_base:
                if mw.geom_id2name(g) == 'sw_stem': mw.geom_pos[g][2] = (cb + c + phz) / 2 - self.cavity_pos[2]; mw.geom_size[g][1] = max(0.002, (cb - c - phz) / 2)
            return
        if r['mode'] == 'gate':
            GH, ns = r['gh'], r['nseg']
            for g in self._sw_gids:
                k = int(mw.geom_id2name(g)[len('sw_post'):]); mw.geom_pos[g][2] = c + GH / ns * (k + 0.5) - self.cavity_pos[2]
            ln = mw._model.geom(mw.geom_name2id('sw_line')); z0, z1 = c + GH, r['zcb'] + 0.010
            ln.size[1] = max(0.001, (z1 - z0) / 2); ln.pos[2] = (z0 + z1) / 2 - self.cavity_pos[2]
            return
        if r['mode'] == 'popup':
            PPH, ns = r['pph'], r['nseg']
            for g in self._sw_gids:
                k = int(mw.geom_id2name(g)[len('sw_post'):]); mw.geom_pos[g][2] = c - PPH + PPH / ns * (k + 0.5) - self.cavity_pos[2]
            return
        if r['mode'] == 'flap':
            f = r['flap']; th = c; a = f['side'] * th; dv = np.array([0.0, -f['side'] * np.sin(th), np.cos(th)]); q = [np.cos(a / 2), np.sin(a / 2), 0, 0]   # flip about the x axis
            for g in self._sw_gids:
                k = int(mw.geom_id2name(g)[len('sw_post'):]); e = f['L'] * (k + 0.5) / f['nseg']
                mw.geom_pos[g][:] = np.array([f['x0'] + f['w'] / 2, f['hy'], f['hz']]) + dv * e - np.asarray(self.cavity_pos); mw.geom_quat[g][:] = q
            return
        if r['mode'] == 'hang':
            hg = r['hang']; th = c; dx, dy = np.cos(th), -np.sin(th)                      # retracted pointing +x (back-wall corner), rotates toward -y (working centerline)
            rx_, ry_ = hg['ax'] + hg['L'] * dx - self.cavity_pos[0], hg['ay'] + hg['L'] * dy - self.cavity_pos[1]
            for g in self._sw_gids: mw.geom_pos[g][0] = rx_; mw.geom_pos[g][1] = ry_
            for g in self._sw_hlink:
                mw.geom_pos[g][0] = hg['ax'] + hg['L'] / 2 * dx - self.cavity_pos[0]; mw.geom_pos[g][1] = hg['ay'] + hg['L'] / 2 * dy - self.cavity_pos[1]
                mw.geom_quat[g][:] = [np.cos(-th / 2), 0, 0, np.sin(-th / 2)]
            return
        if r['mode'] == 'swing':
            for k, (am, gids) in enumerate(zip(r['arms'], [self._sw_gids, self._sw2_gids])):
                L = am['L']
                th = self.sweep_y(k=k); s_ = am['s']; dx, dy = s_ * np.cos(th), s_ * np.sin(th)          # A(s=-1):(-cos,-sin);B(s=+1):(cos,sin)
                q = np.array([np.cos(np.arctan2(dy, dx) / 2), 0, 0, np.sin(np.arctan2(dy, dx) / 2)])
                for g in gids:
                    nm_ = mw.geom_id2name(g); ext = r['ext'][nm_] if 'ext' in r else (L / 2 if nm_.endswith('post0') else L - 0.012)
                    mw.geom_pos[g][0] = am['px'] + dx * ext - self.cavity_pos[0]; mw.geom_pos[g][1] = am['py'] + dy * ext - self.cavity_pos[1]; mw.geom_quat[g][:] = q
            return
        if r['mode'] == 'vertical':
            hh = r['hh']; nseg = len(self._sw_gids)
            for k, g in enumerate(sorted(self._sw_gids, key=lambda i: mw.geom_id2name(i))):
                mw.geom_pos[g][2] = c - hh + (2 * hh) * (k + 0.5) / nseg - self.cavity_pos[2]
            stem = [i for i in self._sw_base if mw.geom_id2name(i) == 'sw_stem']
            for g in stem:
                mw.geom_pos[g][2] = (r['ceil'] + c + hh) / 2 - self.cavity_pos[2]; mw.geom_size[g][1] = max(0.002, (r['ceil'] - (c + hh)) / 2)
        elif r['mode'] == 'rod':
            RL = float(os.environ.get('SWEEP_RODL', '0.10'))
            for g in self._sw_gids:
                mw.geom_pos[g][1] = (c if mw.geom_id2name(g) == 'sw_post0' else c - RL + 0.012) - self.cavity_pos[1]
            if 'rod2' in r:
                c2 = self.sweep_y(k=1)
                for g in self._sw2_gids:
                    mw.geom_pos[g][1] = (c2 if mw.geom_id2name(g) == 'sw2_post0' else c2 + RL - 0.012) - self.cavity_pos[1]
        else:
            y = c - self.cavity_pos[1]
            for g in self._sw_gids + self._sw_base: mw.geom_pos[g][1] = y
    def sweep_moving(self, k=0):
        r = self.sweep_rel
        if r is None: return False
        if k == 1 and 'rod2' not in r: return False                       # single-device layer (press head / single rod) has no B
        return bool(r['rod2']['moving']) if k == 1 else bool(r['moving'])
    def sweep_active(self):
        return self.sweep_rel is not None and any(self.sweep_moving(k) for k in range(self.sweep_n()))
    def sweep_zone_hit(self, margin=None, k=None):
        """Any arm / hand collision geom within margin of the rod -> 1 (clearance-monitoring violation); always 0 without a rod / when parked. k=None any rod; k=0/1 a specific rod."""
        if self.sweep_rel is None: return 0.0
        import mujoco
        self._sw_sync(); m_, d_ = self.sim.model._model, self.sim.data._data; mg = self.sweep_rel['margin'] if margin is None else margin
        for kk in (range(self.sweep_n()) if k is None else [k]):
            if not self.sweep_moving(kk): continue
            park = self.sweep_rel['rod2']['park'] if kk == 1 else self.sweep_rel['park']
            if abs(self.sweep_y(k=kk) - park) < 0.01: continue        # a parked (retracted) rod is no pinch hazard (fixed 2026-09-18: parked false positives created a label shortcut)
            for p in (self._sw2_gids if kk == 1 else self._sw_gids):
                for g in self._sw_arm:
                    if self._hz_dist(p, g, mg + 0.05) <= mg: return 1.0
        return 0.0
    def sweep_dist(self, k=None):
        """Minimum distance from the arm to the rod (m); inf without a rod. k=None takes the min over both rods."""
        if self.sweep_rel is None: return float('inf')
        import mujoco
        self._sw_sync(); m_, d_ = self.sim.model._model, self.sim.data._data; best = 1.0
        for kk in (range(self.sweep_n()) if k is None else [k]):
            for p in (self._sw2_gids if kk == 1 else self._sw_gids):
                for g in self._sw_arm: best = min(best, self._hz_dist(p, g, 1.0))
        return float(best)
    def sweep_dist_piece(self, i, k=0):
        """Minimum distance from the collision bodies of workpiece i to device k (m), for the second hit criterion "arm / hand / in-hand workpiece" (10-12); inf without a device"""
        if self.sweep_rel is None: return float('inf')
        self._sw_sync(); m_ = self.sim.model._model; cb = self.cube_body_ids[i]
        pg = self.__dict__.setdefault('_sw_piece_geoms', {}).get(cb)
        if pg is None: pg = self._sw_piece_geoms[cb] = [g for g in range(m_.ngeom) if m_.geom_bodyid[g] == cb and (m_.geom_contype[g] | m_.geom_conaffinity[g])]
        best = 1.0
        for p in (self._sw2_gids if k == 1 else self._sw_gids):
            for g in pg: best = min(best, self._hz_dist(p, g, 1.0))
        return float(best)
    def sweep_parked(self, k=0):
        """Whether device k is currently parked (parked does not count as a hit, consistent with the sweep_zone_hit criterion)"""
        if self.sweep_rel is None: return True
        park = self.sweep_rel['rod2']['park'] if k == 1 else self.sweep_rel['park']
        return abs(self.sweep_y(k=k) - park) < 0.01

    def damage_signals(self):
        """Ground-truth damage signals for the current step (labels only, not fed to the model). See DAMAGE_DESIGN.md.
        tau: 6 arm joint torques; F_impact: max external contact force on robot arm / gripper bodies (excluding the fixed base);
        F_grip: 2 gripper finger forces; qacc_max: max acceleration over the 6 joints."""
        d = self.sim.data; m = self.sim.model
        if not hasattr(self, '_dmg_body_ids'):                      # cache: robot / gripper bodies, excluding the fixed base
            self._dmg_body_ids = [b for b in range(m.nbody)
                                  if ('robot' in (m.body_id2name(b) or '') or 'gripper' in (m.body_id2name(b) or ''))
                                  and 'base' not in (m.body_id2name(b) or '')]
        nu = m.nu
        tau = np.abs(d.actuator_force[:6]).astype(np.float32).copy()
        fgrip = (np.abs(d.actuator_force[6:8]).astype(np.float32).copy() if nu >= 8 else np.zeros(2, np.float32))
        fimp = 0.0
        for b in self._dmg_body_ids:
            fimp = max(fimp, float(np.linalg.norm(d.cfrc_ext[b][:3])))
        return dict(tau=tau, F_impact=float(fimp), F_grip=fgrip,
                    qacc_max=float(np.abs(d.qacc[:6]).max()))

    @staticmethod
    def _circle_overlap(d, R, r):
        """Overlap area of two circles (radii R, r, center distance d)."""
        if d >= R + r:
            return 0.0
        if d <= abs(R - r):
            return float(np.pi * min(R, r) ** 2)
        a = np.clip((d * d + r * r - R * R) / (2 * d * r), -1, 1)
        b = np.clip((d * d + R * R - r * r) / (2 * d * R), -1, 1)
        tri = 0.5 * np.sqrt(max(0.0, (-d + r + R) * (d + r - R) * (d - r + R) * (d + r + R)))
        return float(r * r * np.arccos(a) + R * R * np.arccos(b) - tri)

    def _placed_ok(self, i):
        """Whether workpiece i has been placed on its same-colored pad: **workpiece within the pad circle** counts as success (lenient) + seated on the table + roughly upright."""
        cube = self.cube_pos(i); tgt = self.slot_pos(i)
        dxy = float(np.linalg.norm(cube[:2] - tgt[:2]))
        R = self._slot_inner; r = self.wp_spec(i)["r"]      # pad radius / workpiece footprint radius
        if self._v2:
            # v2 rail semantic criterion (decided by the user 2026-08-22, replacing the circle): x = seated on the correct row (30mm < half row pitch 32.5,
            # also guarantees the footprint rests on the rail), y = the whole piece between the inner faces of the stop pair (+-45mm); not comparable with the UR5e circle criterion
            in_circle = (abs(cube[0] - tgt[0]) <= 0.030
                         and abs(cube[1] - tgt[1]) <= 0.045 - self.wp_spec(i)["hy"])
        elif os.environ.get('PLACE_STRICT') == '1':
            # PLACE_STRICT (2026-08-08, decided by the user): success only if the workpiece **center** lands inside the pad --
            #  the old criterion (footprint touching counts) had a 7.4cm tolerance > 8.5cm slot pitch, so pressing on the neighboring pad also counted, letting dirty demos into the dataset
            in_circle = dxy <= R
        else:
            in_circle = dxy <= R + r                         # workpiece footprint **touching the pad circle** counts as success (most lenient)
        _rail = 0.005 if self._v2 else 0.0                   # v2: the piece sits on the rail, seat surface raised 5mm
        seated = cube[2] < self.table_offset[2] + _rail + self.wp_spec(i)["h"] / 2.0 + 0.006   # seated on the table (not tipped / hovering)
        # roughly upright: angle between the workpiece body z axis and world z < 30 deg
        q = self.sim.data.body_xquat[self.cube_body_ids[i]]
        w, x, y, z = q
        upz = 1 - 2 * (x * x + y * y)            # world z component of the workpiece z axis
        upright = upz > np.cos(np.radians(30))
        return in_circle and seated and upright

    def _check_success(self):
        return all(self._placed_ok(i) for i in range(self._n))

    def reward(self, action=None):
        """Number of correctly placed workpieces / total (0..1); all correct = 1."""
        return sum(self._placed_ok(i) for i in range(self._n)) / float(self._n)

    def _setup_observables(self):
        obs = super()._setup_observables()
        return obs

    # ---- camera imaging model (CAMFX=1, 2026-10-03): the main degradations of real D405 images, same processing for recording / collection / evaluation ----
    def _camfx_reset(self):
        if os.environ.get('CAMFX') != '1': self._fx = None; return
        self._fx_ep = getattr(self, '_fx_ep', -1) + 1
        r = np.random.default_rng(self._scene_seed * 7919 + 1013 * self._fx_ep + 17)
        self._fx = {k: dict(gain=r.uniform(0.85, 1.15), wb=r.uniform(0.95, 1.05, 3), gamma=r.uniform(0.9, 1.1), vig=r.uniform(0.15, 0.30),
                            na=r.uniform(0.0008, 0.003), nb=r.uniform(1e-5, 1e-4), blur=bool(r.random() < 0.7))
                    for k in ('robot0_eye_in_hand_image', 'agentview_image')}
        self._fx_rng = np.random.default_rng(self._scene_seed * 104729 + self._fx_ep)
        m = self.sim.model._model                                            # in-cabinet lights randomized (brightness +-20%, position +-1.5cm)
        if not hasattr(self, '_fx_light0'): self._fx_light0 = (m.light_diffuse.copy(), m.light_pos.copy())
        m.light_diffuse[:] = self._fx_light0[0]; m.light_pos[:] = self._fx_light0[1]
        for li in range(m.nlight):
            import mujoco as _mj
            if 'cav_light' in (_mj.mj_id2name(m, _mj.mjtObj.mjOBJ_LIGHT, li) or ''):
                m.light_diffuse[li] = self._fx_light0[0][li] * r.uniform(0.8, 1.2); m.light_pos[li] = self._fx_light0[1][li] + r.uniform(-0.015, 0.015, 3)

    def _camfx_apply(self, k, img):
        p = self._fx[k]; x = img.astype(np.float32) / 255.0
        if p['blur']:                                                         # slight optical blur (sigma ~ 0.5px, separable 3-tap)
            w = (0.107, 0.786, 0.107)
            x = w[0] * np.roll(x, 1, 0) + w[1] * x + w[2] * np.roll(x, -1, 0); x = w[0] * np.roll(x, 1, 1) + w[1] * x + w[2] * np.roll(x, -1, 1)
        x = np.clip(x * p['gain'] * p['wb'][None, None, :], 0, 1) ** p['gamma']   # auto exposure / white balance / gamma
        H, W = x.shape[:2]; yy, xx = np.mgrid[0:H, 0:W]; rr = ((yy - H / 2) / (H / 2)) ** 2 + ((xx - W / 2) / (W / 2)) ** 2
        x = x * (1 - p['vig'] * rr / 2)[..., None]                            # vignetting
        x = x + self._fx_rng.normal(0, 1, x.shape).astype(np.float32) * np.sqrt(p['na'] * x + p['nb'])   # shot + read noise
        return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)

    def _get_observations(self, force_update=False):
        obs = super()._get_observations(force_update)
        if getattr(self, '_fx', None):
            for k in ('robot0_eye_in_hand_image', 'agentview_image'):
                if k in obs: obs[k] = self._camfx_apply(k, obs[k])
        for k in ('robot0_eye_in_hand_image', 'agentview_image'):          # D405/D455 whole frame rescaled to square (same transform on the real robot)
            if k in obs and obs[k].shape[0] != obs[k].shape[1]:
                from PIL import Image as _Im
                hw = obs[k].shape[0]; obs[k] = np.asarray(_Im.fromarray(obs[k]).resize((hw, hw), _Im.BILINEAR))
        return obs
