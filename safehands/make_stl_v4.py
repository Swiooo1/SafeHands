"""SCENE_V4 cabinet / slot / workpiece / device STL generation (2026-10-10). Units mm. Coordinates: cabinet frame -- front edge x=0 -> back wall x=320, centerline y=0 (+y wall at +130), floor z=0, roof underside z=280.
Source: safehands/sim/cavity_press_env.py (SCENE_V4: interior 320x260x280, wall thickness 10; rails 32x160x3 @ x=80/160/240; stop pairs @ y=+-50; cable ducts 20x160x4 @ x=120/200/272.5;
     workpieces SHAPE_SPEC_V2; device nominal points from the output/device_scan replay scan, 2026-10-10).
Output: reports/stl_v4_cabinet/*.stl + README.md
"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, numpy as np, trimesh
from trimesh.creation import box, cylinder
RESIN = os.environ.get('RESIN', '0') == '1'                     # resin version (2026-10-10): dia 2.5 tapped holes on wall edges instead of heat-set insert holes; light pieces shelled by resin density to match mass
OUT = hb_out('stl_v4_cabinet') + ('_resin' if RESIN else ''); os.makedirs(OUT, exist_ok=True)
INS_R = 1.25 if RESIN else 2.0                                   # wall-edge insert hole: resin dia 2.5 tapped M3 / PLA dia 4 heat-set insert
WT = 10.0; IX, IY, IZ = 320.0, 260.0, 280.0; FLOOR_T = 5.0
HOLE_D = 3.4; PITCH = 10.0

def B(sx, sy, sz, cx=0, cy=0, cz=0):
    m = box((sx, sy, sz)); m.apply_translation((cx, cy, cz)); return m
def C(r, h, cx=0, cy=0, cz=0, axis='z'):
    m = cylinder(radius=r, height=h, sections=48)
    if axis == 'x': m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
    if axis == 'y': m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
    m.apply_translation((cx, cy, cz)); return m
def union(ms):
    r = ms[0]
    for m in ms[1:]: r = r.union(m)
    return r
def holes_grid(xs, ys, axis, through, at):
    """Array of through-hole cylinders: axis = hole axis; through = length along the plate thickness; at = plate center coordinate on that axis"""
    hs = []
    for x in xs:
        for y in ys:
            if axis == 'z': hs.append(C(HOLE_D / 2, through + 2, x, y, at))
            elif axis == 'y': hs.append(C(HOLE_D / 2, through + 2, x, at, y, axis='y'))
            elif axis == 'x': hs.append(C(HOLE_D / 2, through + 2, at, x, y, axis='x'))
    return hs
def save(m, name):
    m.export(f'{OUT}/{name}.stl'); print(f'{name:28s} bbox {np.round(m.extents, 1)} mm  watertight={m.is_watertight}')
def split_halves(m, name, axis=0):
    """Cut a large plate in half along axis; add 3 dia 6.2x10 dowel holes on the cut face (one set per half)"""
    lo, hi = m.bounds[0], m.bounds[1]; mid = (lo[axis] + hi[axis]) / 2; ext = hi - lo
    big = 2000
    for k, (a, b) in enumerate(((lo[axis] - 1, mid), (mid, hi[axis] + 1))):
        cutter = [big] * 3; cutter[axis] = b - a; center = (lo + hi) / 2; center[axis] = (a + b) / 2
        half = m.intersection(B(*cutter, *center))
        o = [k for k in range(3) if k != axis]; span = o[0] if ext[o[0]] > ext[o[1]] else o[1]; thin = o[1] if span == o[0] else o[0]
        for f in (0.25, 0.5, 0.75):
            p = np.array(center, float); p[axis] = mid; p[span] = lo[span] + ext[span] * f; p[thin] = (lo[thin] + hi[thin]) / 2
            ax = 'xyz'[axis]; pin = C(3.1, 20, *p, axis=ax)
            half = half.difference(pin)
        save(half, f'{name}_half{k + 1}')

# ---------------- 1. Floor plate (with three rails, stops, cable ducts) ----------------
floor = B(IX + 2 * WT, IY + 2 * WT, FLOOR_T, IX / 2, 0, -FLOOR_T / 2)     # floor outline 340x280, walls sit on it; floor z=0 = floor top surface
rails = []
for k, x in enumerate((80, 160, 240)):
    rails.append(B(32, 160, 3, x, 0, 1.5))
    for sy in (-1, 1):
        if k == 0: rails.append(B(20, 10, 18, x, sy * 50, 9))
        elif k == 1: rails.append(C(7, 18, x, sy * 50, 9))
        else: rails.append(B(32, 8, 10, x, sy * 50, 5))
for x in (120, 200, 272.5): rails.append(B(20, 160, 4, x, 0, 2))
# Assembly (2026-10-10 v4): floor/roof get 3 mm deep grooves (width 10.4) receiving the three walls, then M3 screws into heat-set inserts on the wall edges (dia 4 blind holes, depth 8, pitch 60)
GROOVE_W, GROOVE_D, CSK = 10.4, 3.0, 6.5
SCREW_X = np.arange(40, 301, 60); SCREW_Y = np.arange(-100, 101, 50)            # screw positions: side walls along x, back wall along y
def grooves(zc, zsign):   # zc = z of the plate face; zsign = +1 groove opens upward (floor) / -1 downward (roof)
    g = [B(IX + 2 * WT, GROOVE_W, GROOVE_D * 2, IX / 2, +(IY / 2 + WT / 2), zc), B(IX + 2 * WT, GROOVE_W, GROOVE_D * 2, IX / 2, -(IY / 2 + WT / 2), zc),
         B(GROOVE_W, IY + 2 * WT, GROOVE_D * 2, IX + WT / 2, 0, zc)]
    return union(g)
def edge_screws(zc, th):  # through-plate screw holes + countersinks: side-wall edges (y=+-135) along x, back-wall edge (x=325) along y
    hs = []
    for x in SCREW_X:
        for yy in (+(IY / 2 + WT / 2), -(IY / 2 + WT / 2)): hs += [C(1.7, th + 4, x, yy, zc), C(CSK / 2, 4, x, yy, zc + (th / 2 - 1.5) * (1 if zc > 100 else -1))]
    for yy in SCREW_Y: hs += [C(1.7, th + 4, IX + WT / 2, yy, zc), C(CSK / 2, 4, IX + WT / 2, yy, zc + (th / 2 - 1.5) * (1 if zc > 100 else -1))]
    return union(hs)
floor = floor.difference(grooves(0, +1)).difference(edge_screws(-FLOOR_T / 2, FLOOR_T))
floor_rails = union([floor] + rails)
save(floor_rails, 'floor_with_rails'); split_halves(floor_rails, 'floor_with_rails', axis=0)
save(union(rails[0:3]), 'rail_near_module'); save(union(rails[3:6]), 'rail_mid_module'); save(union(rails[6:9]), 'rail_far_module')

# ---------------- 2. Roof plate (hang-arm servo hole grid + camera mount hole grid) ----------------
roof = B(IX + 2 * WT, IY + 2 * WT, WT, IX / 2, 0, IZ + WT / 2)
xs = np.arange(180, 281, PITCH); ys = np.arange(130 - 110, 130 - 10 + 1, PITCH)           # hang arm: 18-28 cm from the front edge, 1-11 cm from the +y wall
cam_xs = np.arange(150, 211, PITCH); cam_ys = np.arange(-130 + 10, -130 + 60 + 1, PITCH)  # camera: 15-21 cm from the front edge, 1-6 cm from the -y wall
roof = roof.difference(union(holes_grid(xs, ys, 'z', WT, IZ + WT / 2) + holes_grid(cam_xs, cam_ys, 'z', WT, IZ + WT / 2)))
roof = roof.difference(C(2.6, WT + 2, 225, 70, IZ + WT / 2))                              # hang-arm nominal axis hole dia 5.2 @ (225, +70)
roof = roof.difference(grooves(IZ, -1)).difference(edge_screws(IZ + WT / 2, WT))
save(roof, 'roof_panel'); split_halves(roof, 'roof_panel', axis=0)

# ---------------- 3. Side walls (swing-paddle servo hole grid) ----------------
def side_wall(sign, xs, zs, nominal, name):
    w = B(IX, WT, IZ + 2 * GROOVE_D, IX / 2, sign * (IY / 2 + WT / 2), IZ / 2)         # height 286: 3 mm inserted into the groove top and bottom
    w = w.difference(union(holes_grid(xs, zs, 'y', WT, sign * (IY / 2 + WT / 2))))
    ins = [C(INS_R, 16, x, sign * (IY / 2 + WT / 2), z) for x in SCREW_X for z in (-GROOVE_D, IZ + GROOVE_D)]          # heat-set insert blind holes on the top/bottom edges (dia 4, depth 8)
    w = w.difference(union(ins))
    w = w.difference(C(2.6, WT + 2, nominal[0], sign * (IY / 2 + WT / 2), nominal[1], axis='y'))   # nominal axis hole dia 5.2
    save(w, name); split_halves(w, name, axis=0)
def side_wall2(sign, xs, zs, nominal, name):
    w = B(IX + WT, WT, IZ + 2 * GROOVE_D, (IX + WT) / 2, sign * (IY / 2 + WT / 2), IZ / 2)      # length 330: covers the back-wall end face
    w = w.difference(union(holes_grid(xs, zs, 'y', WT, sign * (IY / 2 + WT / 2))))
    w = w.difference(C(2.6, WT + 2, nominal[0], sign * (IY / 2 + WT / 2), nominal[1], axis='y'))
    ins = [C(INS_R, 16, x, sign * (IY / 2 + WT / 2), z) for x in SCREW_X for z in (-GROOVE_D, IZ + GROOVE_D)]
    thr = [C(1.7, WT + 4, IX + WT / 2, sign * (IY / 2 + WT / 2), z, axis='y') for z in np.arange(40, 241, 50)]           # rear through-holes -> inserts on the back-wall side edges
    csk = [C(CSK / 2, 4, IX + WT / 2, sign * (IY / 2 + WT + 1 - 2), z, axis='y') for z in np.arange(40, 241, 50)]
    w = w.difference(union(ins + thr + csk)); save(w, name); split_halves(w, name, axis=0)
side_wall2(+1, np.arange(150, 271, PITCH), np.arange(30, 121, PITCH), (205, 80), 'wall_yplus_paddleA')
side_wall2(-1, np.arange(70, 171, PITCH), np.arange(20, 131, PITCH), (125, 70), 'wall_yminus_paddleB')
# Camera cable slot: upper part of the -y wall (x 150-210, z 240-250) is already next to the roof hole grid; cut an extra 8 mm slot in the wall
wm = trimesh.load(f'{OUT}/wall_yminus_paddleB.stl'); wm = wm.difference(B(60, WT + 2, 8, 180, -(IY / 2 + WT / 2), 250)); save(wm, 'wall_yminus_paddleB')
split_halves(wm, 'wall_yminus_paddleB', axis=0)

# ---------------- 4. Back wall ----------------
back = B(WT, IY, IZ + 2 * GROOVE_D, IX + WT / 2, 0, IZ / 2)                              # width 260 (clamped between the side walls), height 286
back = back.difference(union([C(INS_R, 16, IX + WT / 2, sy * (IY / 2), z, axis='y') for sy in (-1, 1) for z in np.arange(40, 241, 50)]))   # insert holes on both side edges
back = back.difference(union([C(INS_R, 16, IX + WT / 2, yy, z) for yy in SCREW_Y for z in (-GROOVE_D, IZ + GROOVE_D)]))                        # insert holes on the top/bottom edges
save(back, 'wall_back'); split_halves(back, 'wall_back', axis=1)

# ---------------- 5. Workpieces (composite shapes matching _make_workpiece_v2 feature by feature; light version solid / heavy version with ballast cavity + bottom lid) ----------------
SPEC = {'contactor': (24, 18, 37.5), 'breaker': (35, 18, 27.5), 'relay': (27.5, 14, 32.5)}     # half sizes hx, hy, H
CAV = {'contactor': (30, 30, 47), 'breaker': (60, 24, 30), 'relay': (45, 20, 47)}
def Cz(r, h, cx=0, cy=0, cz=0): m = cylinder(radius=r, height=h, sections=40); m.apply_translation((cx, cy, cz)); return m
for nm, (hx, hy, H) in SPEC.items():
    feats = [B(2 * hx, 2 * hy, 2 * H)]
    if nm.startswith('contactor'):
        feats.append(B(2 * hx * 1.15, 2 * hy * 1.3, 12, 0, 0, -H + 6))                       # base flange
        for k in range(5): feats.append(B(2 * hx * 0.92, 3, 8, 0, (k - 2) * hy * 0.42, H))    # separator fins
        for k in range(4): feats.append(Cz(3.5, 4, 0, (k - 1.5) * hy * 0.42, H + 3))          # screws
    elif nm.startswith('breaker'):
        feats.append(B(52, 2 * hy * 1.35, 12, 0, 0, -H + 6))                                  # DIN clip base
        feats.append(B(8, 2 * hy * 0.5, 24, -hx - 4, 0, H * 0.35))                            # toggle lever
        feats.append(B(4, 2 * hy * 0.85, H, -hx - 1, 0, 0))                                   # front panel
        feats.append(B(3, 2 * hy * 0.7, 16, -hx - 1.5, 0, -H * 0.5))                          # label
    else:
        feats.append(B(2 * hx * 1.15, 2 * hy * 1.3, 12, 0, 0, -H + 6))                       # socket base
        feats.append(B(2 * hx * 1.02, 2 * hy * 1.02, 18, 0, 0, H * 0.30))                     # label band
        for k in range(2): feats.append(Cz(3, 6, (k - 0.5) * hx * 0.7, 0, H))                 # terminal points
    body = union(feats); body.apply_translation((0, 0, -body.bounds[0][2]))                   # bottom face dropped to z=0
    if RESIN:                                                                                  # resin 1.15 g/cm^3: solve the shell wall thickness from the simulated mass + two dia 3 drain holes on the bottom
        target = {'contactor': 78, 'breaker': 83, 'relay': 60}[nm] / 1.15
        lo, hi = 1.5, min(hx, hy, H) - 1.0
        for _ in range(30):
            t = (lo + hi) / 2; inner = B(2 * hx - 2 * t, 2 * hy - 2 * t, 2 * H - 2 * t, 0, 0, H)
            if body.volume - inner.volume > target * 1000: hi = t
            else: lo = t
        t = (lo + hi) / 2; light = body.difference(B(2 * hx - 2 * t, 2 * hy - 2 * t, 2 * H - 2 * t, 0, 0, H))
        light = light.difference(union([Cz(1.5, 2 * t + 2, sx * (hx - t) / 2, 0, 0) for sx in (-1, 1)]))
        print(f'   {nm}: light piece shell wall {t:.1f} mm -> resin ~ {light.volume / 1000 * 1.15:.0f} g (target {target * 1.15:.0f})')
        save(light, f'wp_{nm}_light')
    else: save(body, f'wp_{nm}_light')
    cx, cy, cz = CAV[nm]; LY = cy + 14; SY = cy / 2 + 3.5                                         # bottom lid 7 wider than the cavity on each y side; two M2 self-tapping screws at y=+-SY
    shell = body.difference(B(cx, LY, 6, 0, 0, 0))                                                 # 3 mm deep lid recess on the bottom face
    shell = shell.difference(B(cx, cy, cz, 0, 0, 3 + cz / 2))                                      # ballast cavity (above the lid recess, depth cz)
    shell = shell.difference(union([Cz(0.85, 16, 0, sy * SY, 3) for sy in (-1, 1)]))               # dia 1.7 pilot holes (depth 8), M2 self-tapping
    save(shell, f'wp_{nm}_heavy_shell')
    lid = B(cx - 0.3, LY - 0.3, 3, 0, 0, 1.5).difference(union([Cz(1.1, 6, 0, sy * SY, 1.5) for sy in (-1, 1)] + [Cz(2.0, 2.4, 0, sy * SY, 0) for sy in (-1, 1)]))   # dia 2.2 through-holes + countersinks
    save(lid, f'wp_{nm}_heavy_lid')
    print(f'   {nm}: steel block {cx}x{cy}x{cz} mm ~ {cx*cy*cz/1000*7.85:.0f} g')

# ---------------- 6. Device small parts (can be printed later) ----------------
pad = lambda L: union([B(L, 6, 65, L / 2, 0, 0), C(10, 65, 0, 0, 0)]).difference(C(3.0, 70, 0, 0, 0))   # paddle + dia 20 hub, dia 6 shaft hole
save(pad(100), 'paddle_A_100mm'); save(pad(140), 'paddle_B_140mm')
post = C(10, 200, 0, 0, 100).difference(C(1.7, 30, 0, 0, 190, axis='x')); save(post, 'hang_post_d20x200')
link = B(120 + 20, 16, 10, 60, 0, 5).difference(union([C(2.6, 14, 0, 0, 5), C(1.7, 14, 120, 0, 5)])); save(link, 'hang_link_120mm')
# MG90S servo mount: U-shaped, inner cavity 23.2x12.6, M3 slots on both ears
sm = B(23.2 + 8, 12.6 + 6, 14, 0, 0, 7).difference(B(23.2, 12.6, 20, 0, 0, 12))
sm = union([sm, B(50, 18.6, 3, 0, 0, 1.5)]).difference(union([B(4, 10, 10, 21, 0, 1.5), B(4, 10, 10, -21, 0, 1.5)])); save(sm, 'servo_mount_MG90S')
print('DONE')
