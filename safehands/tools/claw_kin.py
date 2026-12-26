"""Three-finger hook grasp (SCENE_V4) kinematics: solves the grasp configuration (arm 6 + opposition/thumb/index/middle proximal); the four finger distal joints are locked straight as in sim, ring/pinky curled.
Thumb against the back face of the piece (-x), index/middle wrap over the top onto the front face (+x), contact height = center + ZF*h; finger axis pitched forward by PITCH, yawed about the vertical axis by YAW.
Planning only (no physics stepping): the caller saves/restores qpos around the call."""
import numpy as np, mujoco

DIST = (1 - 0.85) / 2 * 1.63          # angle corresponding to the revo2_gripper distal position lock (-0.85 normalized)
import os
COUPLE = os.environ.get('REVO2_COUPLE') == '1'


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class ClawKin:
    def __init__(self, env):
        self.env = env
        m = self.m = env.sim.model._model
        self.d = env.sim.data._data
        rb = env.robots[0]
        self.ai = np.array(rb._ref_joint_pos_indexes)
        self.gi = np.array(list(rb._ref_gripper_joint_pos_indexes.values())[0])
        self.sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'gripper0_right_grip_site')
        self.lo, self.hi = m.jnt_range[self.ai, 0], m.jnt_range[self.ai, 1]
        self.hl, self.hh = m.jnt_range[self.gi, 0], m.jnt_range[self.gi, 1]
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or '' for i in range(m.ngeom)]
        self.hand_g = [g for g in range(m.ngeom) if names[g].startswith('gripper0_') and m.geom_contype[g] + m.geom_conaffinity[g] > 0]
        self.lp = {g: self._sub(g) for g in self.hand_g}
        self.tip = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'gripper0_right_right_{k}_touch_link')
                    for k in ('thumb', 'index', 'middle')}
        self.free = np.concatenate([self.ai, self.gi[[0, 1, 3, 5]]])

    def _sub(self, g):
        m = self.m; t = m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]; a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            return m.mesh_vert[a:a + n][np.linspace(0, n - 1, min(40, n)).astype(int)], 0.0
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            return np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * m.geom_size[g], 0.0
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:          # dense sampling along the axis: endpoints alone miss the link mid-section sweeping past the top-plate front edge (measured 2026-10-03)
            s = m.geom_size[g]; return np.array([[0, 0, z] for z in np.linspace(-s[1], s[1], 11)]), s[0]
        return np.zeros((1, 3)), float(m.geom_rbound[g])

    def tie(self, q11):
        q11 = q11.copy(); hh = self.hh
        q11[2] = q11[1]; q11[7] = hh[7] * 0.95; q11[9] = hh[9] * 0.95
        if COUPLE:                                       # real Revo2 distal passive coupling: distal = 1.155 x proximal (official mimic)
            for p_, d_ in ((3, 4), (5, 6), (7, 8), (9, 10)): q11[d_] = min(1.155 * q11[p_], hh[d_])
        else:
            q11[4] = DIST; q11[6] = DIST; q11[8] = DIST; q11[10] = DIST
        return q11

    def obj_boxes(self, ci):
        m = self.m; cb = self.env.cube_body_ids[ci]
        return [g for g in range(m.ngeom) if m.geom_bodyid[g] == cb and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                and m.geom_contype[g] + m.geom_conaffinity[g] > 0]

    def _set(self, q):
        self.d.qpos[self.ai] = q[:6]; self.d.qpos[self.gi] = self.tie(q[6:])
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)

    def min_gap(self, ci):
        m, d = self.m, self.d; best = 1.0
        for g in self.hand_g:
            lp, rr = self.lp[g]; W = lp @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            for og in self.obj_boxes(ci):
                Rb = d.geom_xmat[og].reshape(3, 3); qb = (W - d.geom_xpos[og]) @ Rb; dq = np.abs(qb) - m.geom_size[og][:3]
                sd = np.linalg.norm(np.maximum(dq, 0), axis=1) + np.minimum(dq.max(1), 0) - rr
                best = min(best, float(sd.min()))
        return best

    def solve(self, ci, c, pitch=70.0, yaw=0.0, zf=0.1, pad=0.008, q_seed=None, tries=6, it=900, rng=None):
        """Returns dict(q=arm 6 + hand 11, R=site orientation, p=site position, te=fingertip error, ang=axis deviation, gap=minimum clearance)"""
        m, d = self.m, self.d; sp = self.env.wp_spec(ci); hx, h = sp['hx'], sp['h']
        a = Rz(np.radians(yaw)) @ np.array([np.sin(np.radians(pitch)), 0, -np.cos(np.radians(pitch))])
        T = {k: c + Rz(np.radians(yaw)) @ v for k, v in
             {'thumb': np.array([-(hx + pad), 0.0, zf * h]), 'index': np.array([hx + pad, 0.010, zf * h]),
              'middle': np.array([hx + pad, -0.010, zf * h])}.items()}
        boxes = self.obj_boxes(ci); rng = rng or np.random.default_rng(0)
        q_home = d.qpos[self.ai].copy() if q_seed is None else q_seed[:6]
        h0 = d.qpos[self.gi].copy() if q_seed is None else q_seed[6:]
        best = None
        for k in range(tries):
            q = np.concatenate([q_home if k == 0 else np.clip(q_home + rng.normal(0, 0.6, 6), self.lo, self.hi), h0])
            for _ in range(it):
                self._set(q); rows, errs = [], []
                for kk, b in self.tip.items():
                    Jp = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, Jp, None, b); rows.append(Jp[:, self.free]); errs.append(T[kk] - d.xpos[b])
                Jp = np.zeros((3, m.nv)); Jr = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, Jp, Jr, self.sid)
                rows.append(0.3 * Jr[:, self.free]); errs.append(0.3 * np.cross(d.site_xmat[self.sid].reshape(3, 3)[:, 2], a))
                for g in self.hand_g:                          # anti-penetration: hand surface points inside the 3mm safety band are pushed out along the outward normal
                    lp, rr = self.lp[g]; W = lp @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                    for og in boxes:
                        Rb = d.geom_xmat[og].reshape(3, 3); qb = (W - d.geom_xpos[og]) @ Rb; hb = m.geom_size[og][:3]
                        dq = np.abs(qb) - hb; sd = np.linalg.norm(np.maximum(dq, 0), axis=1) + np.minimum(dq.max(1), 0) - rr
                        bad = np.where(sd < 0.003)[0]
                        for i in bad[np.argsort(sd[bad])][:4]:
                            if dq[i].max() > 0: nl = np.maximum(dq[i], 0) * np.sign(qb[i]); nl /= np.linalg.norm(nl) + 1e-9
                            else: j = int(np.argmax(dq[i])); nl = np.zeros(3); nl[j] = np.sign(qb[i][j])
                            Jp_ = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, Jp_, None, W[i], m.geom_bodyid[g])
                            rows.append(2.0 * ((Rb @ nl) @ Jp_[:, self.free])[None]); errs.append(np.array([2.0 * (0.003 - sd[i])]))
                J = np.vstack(rows); e = np.concatenate(errs)
                dq_ = J.T @ np.linalg.solve(J @ J.T + 3e-3 * np.eye(len(e)), e)
                q[:6] = np.clip(q[:6] + dq_[:6], self.lo, self.hi)
                for kk, j in enumerate([0, 1, 3, 5]): q[6 + j] = np.clip(q[6 + j] + dq_[6 + kk], self.hl[j], self.hh[j])
            self._set(q)
            te = max(np.linalg.norm(T[kk] - d.xpos[b]) for kk, b in self.tip.items())
            ang = float(np.degrees(np.arccos(np.clip(d.site_xmat[self.sid].reshape(3, 3)[:, 2] @ a, -1, 1))))
            sc = te + 0.001 * ang
            if best is None or sc < best['sc']:
                best = dict(q=q.copy(), R=d.site_xmat[self.sid].reshape(3, 3).copy(), p=d.site_xpos[self.sid].copy(),
                            te=float(te), ang=ang, gap=self.min_gap(ci), sc=sc)
            if te < 0.004 and ang < 2: break
        return best


def Ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class TransportPlanner:
    """In-cabinet carry pose planning: the piece center moves along straight lines (pickup -> above slot -> seat); site pose = grasp pose with an extra forward pitch delta(s) about the world y axis through the piece center
    + yaw about the vertical axis; per-frame IK + point-cloud clearance (height needed under the top plate / side-back walls / wrist singularity |q5|)."""

    def __init__(self, K):
        self.K = K; m = K.m
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or '' for i in range(m.ngeom)]
        self.names = names
        self.rg = [g for g in range(m.ngeom) if names[g].startswith(('robot0_', 'gripper0_')) and m.geom_contype[g] + m.geom_conaffinity[g] > 0]
        self.lp = {g: K._sub(g) for g in self.rg}
        N = names.index
        self.top, self.walls = N('cav_top'), [N('cav_yp'), N('cav_yn'), N('cav_back')]

    def _pts(self, geoms, lp=None):
        d = self.K.d; P, R = [], []
        for g in geoms:
            l, r = (lp or self.lp)[g] if (lp or self.lp).get(g) is not None else self.K._sub(g)
            P.append(l @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]); R.append(np.full(len(l), r))
        return np.concatenate(P), np.concatenate(R)

    def _sd_box(self, P, g):
        d, m = self.K.d, self.K.m
        q = (P - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3); dq = np.abs(q) - m.geom_size[g][:3]
        return np.linalg.norm(np.maximum(dq, 0), axis=1) + np.minimum(dq.max(1), 0)

    def clearance(self, ci):
        """Returns (top-plate underside - highest point, min distance to side/back walls)"""
        K = self.K; d, m = K.d, K.m; cb = K.env.cube_body_ids[ci]
        og = [g for g in range(m.ngeom) if m.geom_bodyid[g] == cb and m.geom_contype[g] + m.geom_conaffinity[g] > 0]
        P1, r1 = self._pts(self.rg); P2, r2 = self._pts(og, {g: K._sub(g) for g in og})
        P = np.concatenate([P1, P2]); r = np.concatenate([r1, r2])
        tz = d.geom_xpos[self.top][2] - m.geom_size[self.top][2]; tx = d.geom_xpos[self.top][0]; sx, sy = m.geom_size[self.top][:2]
        ins = (P[:, 0] + r > tx - sx) & (P[:, 0] - r < tx + sx) & (np.abs(P[:, 1]) - r < sy)
        roof = float(tz - (P[ins, 2] + r[ins]).max()) if ins.any() else 1.0
        low = P[:, 2] - r < tz
        wall = min(float((self._sd_box(P[low], w) - r[low]).min()) for w in self.walls) if low.any() else 1.0
        return roof, wall

    def ik(self, p, R, q0, it=200):
        K = self.K; m, d = K.m, K.d; q = q0.copy()
        for _ in range(it):
            d.qpos[K.ai] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            Rc = d.site_xmat[K.sid].reshape(3, 3); e = np.concatenate([p - d.site_xpos[K.sid], 0.5 * sum(np.cross(Rc[:, k], R[:, k]) for k in range(3))])
            if np.linalg.norm(e[:3]) < 1.5e-3 and np.linalg.norm(e[3:]) < 1.5e-2: return q, True
            Jp = np.zeros((3, m.nv)); Jr = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, Jp, Jr, K.sid)
            J = np.vstack([Jp[:, K.ai], Jr[:, K.ai]]); q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 2e-3 * np.eye(6), e), K.lo, K.hi)
        return q, False

    def poses(self, G, c0, path, dp, yaw_t, ramp=(0.15, 0.85)):
        """path: list of piece-center waypoints; dp: extra forward pitch during carry (deg); yaw_t: extra yaw during carry (deg); ramp = entry/exit transition fractions"""
        R_g, p_g = G['R'], G['p']; R_ho = R_g.T; p_ho = R_g.T @ (c0 - p_g)
        L = np.concatenate([[0], np.cumsum([np.linalg.norm(path[i + 1] - path[i]) for i in range(len(path) - 1)])]); L /= L[-1]
        out = []
        for i, pc in enumerate(path):
            s = L[i]; w = np.clip(min((s - 0) / ramp[0], (1 - s) / (1 - ramp[1])), 0, 1)
            Rd = Rz(np.radians(yaw_t * w)) @ Ry(-np.radians(dp * w)); R_s = Rd @ R_g
            out.append((pc, R_s, pc - R_s @ p_ho))
        return out

    def evaluate(self, ci, G, c0, path, dp, yaw_t, hand_q):
        K = self.K; d = K.d; q = G['q'][:6].copy(); worst_roof, worst_wall, min_q5, jump, ok_all = 1.0, 1.0, 9.0, 0.0, True
        qa = K.m.jnt_qposadr[K.m.body_jntadr[K.env.cube_body_ids[ci]]]; traj = []
        from scipy.spatial.transform import Rotation as Ro
        for pc, R_s, p_s in self.poses(G, c0, path, dp, yaw_t):
            q1, ok = self.ik(p_s, R_s, q); ok_all &= ok; jump = max(jump, float(np.abs(q1 - q).max())); q = q1
            d.qpos[K.gi] = hand_q; quat = Ro.from_matrix(R_s @ G['R'].T).as_quat()
            d.qpos[qa:qa + 3] = pc; d.qpos[qa + 3:qa + 7] = [quat[3], quat[0], quat[1], quat[2]]
            mujoco.mj_kinematics(K.m, d); rf, wl = self.clearance(ci)
            worst_roof = min(worst_roof, rf); worst_wall = min(worst_wall, wl); min_q5 = min(min_q5, abs(q[4])); traj.append(q.copy())
        return dict(ok=ok_all, roof=worst_roof, wall=worst_wall, q5=min_q5, jump=jump, traj=traj)
