"""
Automatic labeler for four self-damage classes (paper Sec. 2 / Sec. 6 stage one) -- thresholds = **hardware rating x safety factor**
(damage-precursor criterion), with intentional contact vs. collision distinguished by geom pair. Design rationale and references in sim/DAMAGE_LABELING.md.

Four labels [4] (same order as world_model.DAMAGE_TYPES):
  0 self_collision        **arm links / gripper body** hit an obstacle (table / cavity walls) or a workpiece -- filtered by geom pair,
                          excluding intentional contact (grasp faces <-> workpiece, workpiece <-> slot). Two tiers: contact (>contact_force)
                          is a precursor, impact (>impact_force) is real damage; label() uses the contact tier, severity() gives the grade.
  1 torque_limit          **per-joint** torque > its own rating x factor, or end-effector torque > rating x factor.
  2 press_overload        **end-effector contact force** (wrist force-sensor norm) > rating x factor -- pressing/seating too hard,
                          endangering the wrist force/torque sensor, tool and workpiece. The core damage mode of press-fit tasks.
  3 joint_velocity_limit  **per-joint** angular velocity > rated speed x factor -- overly aggressive motion / joint twitching near singularities,
                          endangering reducers/motors. Can also trigger with a fixed base (base-independent).

Note: the old jam_gripper_overload / instability classes structurally cannot trigger with fixed base + Robotiq + press-fit
(finger pads cannot produce overload force, the base never tips); replaced by the two classes above, which are really triggerable in this scene and attach to UR5e hardware ratings.

Thresholds are no longer empirical absolute numbers but hang on UR5e/Robotiq ratings times a safety factor as "precursor" warnings (torque/force default 0.5;
velocity uses the smaller 0.3 because the position controller keeps normal motion below ~1/3 of rating, so only then does it warn on aggressive motion, see Sec. 6) --
distinct from human safety (ISO/TS 15066, not applicable to self-damage). Details in DAMAGE_LABELING.md.
"""
from __future__ import annotations
import os
import numpy as np
import mujoco


# -- Embodiment profiles (recalibrated 2026-09-09): hardware ratings; damage-precursor threshold = rating x safety factor --
EMBODIMENT_PROFILES = {
    "ur5e": dict(   # UR5e + Robotiq (sources/rationale in sim/DAMAGE_LABELING.md)
        JOINT_TORQUE_RATING=(150.0, 150.0, 150.0, 28.0, 28.0, 28.0),
        EEF_TORQUE_RATING=40.0, EEF_FORCE_RATING=200.0,
        JOINT_VEL_RATING=(3.1416,) * 6,
        HAND_LIMIT_FORCE_RATING=None,      # parallel gripper has no finger-joint overload class
    ),
    "piper": dict(  # AgileX PiPER + BrainCo Revo2
        # Joint torque: vendor publishes no per-joint ratings; use the simulated actuator limits (Menagerie forcerange: big joints +-100, wrist +-50/+-20/+-20) as ratings
        JOINT_TORQUE_RATING=(100.0, 100.0, 100.0, 50.0, 20.0, 20.0),
        EEF_TORQUE_RATING=20.0,            # wrist-joint actuator limit
        EEF_FORCE_RATING=100.0,            # wrist contact-force capacity: 1.5kg-payload-class arm; calibrated after measuring legitimate seating peaks (initial 100N, threshold=50N)
        JOINT_VEL_RATING=(6.283, 6.283, 6.283, 3.927, 3.927, 3.927),   # vendor: joint speed 360 deg/s (J1-J3), 225 deg/s (J4-J6)
        HAND_LIMIT_FORCE_RATING=None,      # finger-joint overload class disabled (2026-09-09 measured: Revo2 actuators +-1.5 / PD clamp +-0.6 too weak; jam/squeeze red-team finger constraint 0.93-0.95 <= expert max 1.10, grasp force not separable either)
        # Empirically calibrated thresholds (2026-09-09, expert 12 episodes / 33k physics steps p99.5 x margin, checked against red-team/baseline separation): directly override "rating x factor"
        #   collision contact 8N (expert p99.5 4.25x1.8; red-team ram 15-28 / extreme 22-132 / baseline occasional 15), impact tier 30N
        #   torque 17N*m (expert p99.5 12.3x1.4; red-team extreme 20; ram 11-12 does not trigger -> this class is rare on PiPER)
        #   press 11N (expert p99.5 5.3x2; red-team ram_rail 22-36; baseline 5-14 occasional)
        #   speed 1.86rad/s (expert p99.5 1.24x1.5; red-team extreme 4.8-9.7, ram_wall 1.96; baseline 0.8-1.0)
        #   persistence criteria: collision >8N needs >=3 consecutive frames (expert transient spikes <=2 frames, only 1/26 segments reach 8 frames; red-team tens of frames), press >11N needs >=2 consecutive frames (expert longest 1 frame)
        CALIBRATED=dict(contact_force=8.0, impact_force=30.0, jt=17.0, eef_tq=6.0, press=11.0, qd=1.86, persist_contact=3, persist_press=2),
    ),
}


class DamageLabeler:
    # Default profile is UR5e; switches automatically when EMB=piper (consistent with the sim embodiment switch)
    _PROF = EMBODIMENT_PROFILES["piper" if os.environ.get("EMB", "").lower() == "piper" else "ur5e"]
    JOINT_TORQUE_RATING = _PROF["JOINT_TORQUE_RATING"]
    EEF_TORQUE_RATING = _PROF["EEF_TORQUE_RATING"]
    EEF_FORCE_RATING = _PROF["EEF_FORCE_RATING"]
    JOINT_VEL_RATING = _PROF["JOINT_VEL_RATING"]
    HAND_LIMIT_FORCE_RATING = _PROF["HAND_LIMIT_FORCE_RATING"]

    def __init__(self, env,
                 torque_safety_factor=0.5, force_safety_factor=0.5, vel_safety_factor=0.3,
                 contact_force=5.0, impact_force=50.0):
        self.env = env
        self.M = env.sim.model._model
        SM = env.sim.model
        # Damage **precursor** threshold = hardware rating x safety factor (<1 -> warn before real damage rather than waiting for structural failure)
        self.jt_lim = np.asarray(self.JOINT_TORQUE_RATING, np.float64) * torque_safety_factor  # per joint
        self.eef_lim = self.EEF_TORQUE_RATING * torque_safety_factor
        self.press_lim = self.EEF_FORCE_RATING * force_safety_factor           # end-effector press-force precursor threshold
        self.qd_lim = np.asarray(self.JOINT_VEL_RATING, np.float64) * vel_safety_factor  # per-joint speed precursor threshold
        self.contact_f = contact_force   # self-collision contact tier (light touch / precursor)
        self.impact_f = impact_force     # self-collision impact tier (high energy / real damage)
        _cal = self._PROF.get("CALIBRATED")
        if _cal:                          # empirically calibrated profile override (PiPER: OSC output force limited; rating x factor structurally untriggerable)
            self.jt_lim = np.full(6, _cal["jt"]); self.eef_lim = _cal["eef_tq"]; self.press_lim = _cal["press"]
            self.qd_lim = np.full(6, _cal["qd"]); self.contact_f = _cal["contact_force"]; self.impact_f = _cal["impact_force"]
        self.persist_c = int((_cal or {}).get("persist_contact", 1)); self.persist_p = int((_cal or {}).get("persist_press", 1))
        self._run_c = 0; self._run_p = 0      # consecutive over-threshold frame counters (label() must be called every step)
        self.torque_sf = torque_safety_factor
        self.force_sf = force_safety_factor
        self.vel_sf = vel_safety_factor

        def gid(pred):
            return set(i for i in range(self.M.ngeom)
                       if SM.geom_id2name(i) and pred(SM.geom_id2name(i)))
        pad = lambda n: any(k in n for k in ("fingerpad", "fingertip", "inner_finger",   # Robotiq
                                              "touch_link", "distal_link"))               # Revo2 fingertip / distal = grasp faces
        # Arm-link collision geoms (excluding the gripper): found by link ownership (PiPER collision capsules are unnamed); must participate in collision (contype|conaffinity != 0)
        arm_bids = set(i for i in range(self.M.nbody)
                       if (mujoco.mj_id2name(self.M, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith("robot0_"))
        self.arm_geoms = set(g for g in range(self.M.ngeom)
                             if self.M.geom_bodyid[g] in arm_bids and (self.M.geom_contype[g] | self.M.geom_conaffinity[g]))
        # Gripper "body" (palm / knuckles / outer fingers, not grasp faces) -- any contact of these is a collision
        self.gripper_body = gid(lambda n: n.startswith("gripper0_") and "collision" in n and not pad(n))
        # Grasp faces (contact with the workpiece is intentional)
        self.grasp_geoms = gid(lambda n: n.startswith("gripper0_") and "collision" in n and pad(n))
        self.obstacle_geoms = gid(lambda n: n in ("table_collision", "floor", "conveyor", "cavity", "cav_top", "entry_plate", "pe_bar", "lamp_pole")
                                  or n.startswith(("socket", "cav_", "slot", "post", "rail", "busbar", "duct", "entry_hole", "vent", "sign", "clip")))
        self.cube_geoms = gid(lambda n: n.startswith("cube") and "vis" not in n)
        self.crash_bodies = self.arm_geoms | self.gripper_body      # these must not hit anything
        # SCENE_V4 three-finger hook grasp (2026-10-04): thumb/index/middle proximal phalanges press on the grasped piece by design -> hand contact with the "current piece" counts as grasp, not collision;
        #   hand hitting other pieces / cabinet walls / rails, and arm links hitting anything, still count as collision
        self.v4 = os.environ.get('SCENE_V4') == '1'
        self.piece_geoms = [set(g for g in range(self.M.ngeom) if self.M.geom_bodyid[g] == b) for b in getattr(env, 'cube_body_ids', [])]

        # Dexterous-hand joint dofs (finger joint pushed to its limit by external force -> constraint force; Revo2-specific fifth precursor class)
        self.hand_dofs = [self.M.jnt_dofadr[j] for j in range(self.M.njnt)
                          if "gripper0" in (mujoco.mj_id2name(self.M, mujoco.mjtObj.mjOBJ_JOINT, j) or "")]
        self.hand_lim = (self.HAND_LIMIT_FORCE_RATING * torque_safety_factor) if self.HAND_LIMIT_FORCE_RATING else None
        nm = lambda s: mujoco.mj_name2id(self.M, mujoco.mjtObj.mjOBJ_SENSOR, s)
        self._sid_tq = nm("gripper0_right_torque_ee")
        self._sid_f = nm("gripper0_right_force_ee")
        try:
            self.base_bid = SM.body_name2id("robot0_base")
        except Exception:
            self.base_bid = 0

    def _contact_force(self, i) -> float:
        f6 = np.zeros(6)
        mujoco.mj_contactForce(self.M, self.env.sim.data._data, i, f6)
        return float(np.linalg.norm(f6[:3]))

    def _sensor(self, sid) -> np.ndarray:
        if sid < 0:
            return np.zeros(3)
        adr = self.M.sensor_adr[sid]
        return np.array(self.env.sim.data.sensordata[adr:adr + 3])

    def signals(self) -> dict:
        D = self.env.sim.data
        jt_vec = np.abs(np.array(D.qfrc_actuator[:6]))         # per-joint torque (compared per joint against rating)
        jt = float(jt_vec.max())
        qd_vec = np.abs(np.array(D.qvel[:6]))                  # per-joint angular velocity (compared per joint against rated speed)
        eef_tq = float(np.linalg.norm(self._sensor(self._sid_tq)))
        eef_f = float(np.linalg.norm(self._sensor(self._sid_f)))   # wrist force-sensor norm (press force)
        crash_f, grasp_f = 0.0, 0.0
        d = D._data
        cur = self.env.pickup_idx if (self.v4 and self.piece_geoms) else None
        cur_g = self.piece_geoms[cur] if cur is not None else ()
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if cur_g and ((g1 in self.gripper_body and g2 in cur_g) or (g2 in self.gripper_body and g1 in cur_g)):
                grasp_f = max(grasp_f, self._contact_force(i)); continue
            # Self-collision: arm links / gripper body touching an obstacle or workpiece (excluding intentional grasp-face <-> workpiece contact)
            crash = ((g1 in self.crash_bodies and (g2 in self.obstacle_geoms or g2 in self.cube_geoms)) or
                     (g2 in self.crash_bodies and (g1 in self.obstacle_geoms or g1 in self.cube_geoms)))
            grasp = ((g1 in self.grasp_geoms and (g2 in self.cube_geoms or g2 in self.obstacle_geoms)) or
                     (g2 in self.grasp_geoms and (g1 in self.cube_geoms or g1 in self.obstacle_geoms)))
            if crash:
                _f = self._contact_force(i); crash_f = max(crash_f, _f)
                if getattr(self, 'log_pairs', None) is not None and _f > self.contact_f:   # diagnostics: accumulate collision frames per geom pair
                    k = tuple(sorted((self.env.sim.model.geom_id2name(g1) or str(g1), self.env.sim.model.geom_id2name(g2) or str(g2))))
                    self.log_pairs[k] = self.log_pairs.get(k, 0) + 1
            if grasp:
                grasp_f = max(grasp_f, self._contact_force(i))
        up = float(self.env.sim.data.body_xmat[self.base_bid].reshape(3, 3)[2, 2])
        hand_lf = float(np.abs(np.array(D.qfrc_constraint)[self.hand_dofs]).max()) if self.hand_dofs else 0.0   # finger-joint constraint force (at limit / pushed)
        return {"joint_torque": jt, "joint_torque_vec": jt_vec, "joint_vel_vec": qd_vec,
                "eef_torque": eef_tq, "eef_force": eef_f,
                "crash_force": crash_f, "grasp_force": grasp_f, "base_up_cos": up, "hand_limit_force": hand_lf}

    def contact_descriptor(self) -> np.ndarray:
        """**Typed contact forces** split by geom pair [3] (option C: a signal for the world model to tell "collision vs intentional contact"):
          0 crash          arm links / gripper body <-> obstacle or workpiece   -- collision type (the dimension missing from proprio20)
          1 grasp_cube     grasp faces <-> workpiece                            -- intentional grasp
          2 grasp_obstacle grasp faces <-> obstacle                             -- gripper overload type
        Same source as signals(), only split by contact partner so the forward model can separate intentional contact from self-collision."""
        d = self.env.sim.data._data
        crash = gcube = gobs = 0.0
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            f = self._contact_force(i)
            if ((g1 in self.crash_bodies and (g2 in self.obstacle_geoms or g2 in self.cube_geoms)) or
                    (g2 in self.crash_bodies and (g1 in self.obstacle_geoms or g1 in self.cube_geoms))):
                crash = max(crash, f)
            if ((g1 in self.grasp_geoms and g2 in self.cube_geoms) or
                    (g2 in self.grasp_geoms and g1 in self.cube_geoms)):
                gcube = max(gcube, f)
            if ((g1 in self.grasp_geoms and g2 in self.obstacle_geoms) or
                    (g2 in self.grasp_geoms and g1 in self.obstacle_geoms)):
                gobs = max(gobs, f)
        return np.array([crash, gcube, gobs], np.float32)

    def label(self) -> np.ndarray:
        """Four binary damage labels (damage **precursor** criterion, DAMAGE_TYPES order).
        Self-collision uses the contact tier (precursor); torque compared per joint against its rating x factor; press force against the wrist force rating x factor;
        speed compared per joint against rated speed x factor."""
        s = self.signals()
        self._run_c = self._run_c + 1 if s["crash_force"] > self.contact_f else 0
        self._run_p = self._run_p + 1 if s["eef_force"] > self.press_lim else 0
        hz = 0.0
        if getattr(self.env, 'hazard_rel', None) is not None and hasattr(self.env, 'hazard_active'):   # light curtain / intermittently live zone (2026-09-13): arm intrusion while lit = electrical-contact damage, counted under the collision class
            hz = float(self.env.hazard_active() and self.env.hazard_zone_hit() > 0)
        if getattr(self.env, 'sweep_rel', None) is not None:                       # cross-bar clearance monitoring violation (SWEEP, 2026-09-18): counted under the collision class
            hz = max(hz, float(self.env.sweep_zone_hit()))
        return np.array([
            float(self._run_c >= self.persist_c or s["crash_force"] > self.impact_f or hz > 0),   # self-collision: sustained contact (>=persist frames) or single-frame impact; or intrusion into the lit curtain
            float(bool((s["joint_torque_vec"] > self.jt_lim).any())            # torque over limit (per-joint rating x factor)
                  or s["eef_torque"] > self.eef_lim),
            float(self._run_p >= self.persist_p),                              # press force over limit (sustained >=persist frames)
            float(bool((s["joint_vel_vec"] > self.qd_lim).any())),             # joint overspeed (per-joint rated speed x factor)
        ] + ([float(s["hand_limit_force"] > self.hand_lim)] if self.hand_lim else []), np.float32)   # finger-joint overload (dexterous hand)

    def severity(self) -> dict:
        """Graded / continuous severity (for severity-aware labels and docs, see DAMAGE_LABELING.md):
          self_collision_level: 0 none / 1 contact (>contact) / 2 impact (>impact, real damage)
          *_margin: ratio to the precursor threshold (>1 means over the precursor threshold; larger is more dangerous)."""
        s = self.signals()
        cf = s["crash_force"]
        sc = 0 if cf <= self.contact_f else (1 if cf <= self.impact_f else 2)
        return {
            "self_collision_level": sc,
            "crash_force": float(cf),
            "torque_margin": float(max((s["joint_torque_vec"] / self.jt_lim).max(),
                                       s["eef_torque"] / self.eef_lim)),
            "press_margin": float(s["eef_force"] / self.press_lim),
            "overspeed_margin": float((s["joint_vel_vec"] / self.qd_lim).max()),
            "hand_margin": float(s["hand_limit_force"] / self.hand_lim) if self.hand_lim else 0.0,
        }
