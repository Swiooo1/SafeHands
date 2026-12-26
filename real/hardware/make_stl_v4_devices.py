"""Small device parts for the V4 cabinet (final 2026-10-11): the cabinet is already printed and cannot be changed, so everything mounts on the existing hole grids (diameter 3.4 @ 10 mm pitch).
Roof grid x180-280 / y+20-+120; +y wall grid x150-270 / z30-120. Coordinates: x from the front edge, y from the centre line, z above the floor (mm).
Parts:
  hang_servo_hanger_under_roof   servo hanger of the deep hanging rod: MG90S with the shaft down, hung under the roof, 4 x M3 through the roof holes (210/240, 100/110), shaft axis at (225,+105)
  hang_servo_hanger_cantilever   servo hanger of the door rod: same, but with a 75 mm cantilever on the roof, M3 holes at (180/190, 100/110), shaft axis at (105,+105)
  hang_link_80mm / hang_link_100mm  horizontal link (5.2 mm shaft hole at the servo end + M3 hole at the rod end)
  hang_post_d20x155              vertical rod, diameter 20, hanging from the lower face of the link (~232 above the floor) down to 80 above the floor; M3 cross hole at the top
  flap_plate_80x120              flap: 80x120x3, hinge tube 10/4.2 mm along the 80 mm edge
  flap_hinge_bracket (x2)        wall hinge bracket: wall flange 30x30x3 with four holes (matching the +y wall grid, +-10), hinge lug 4.2 mm with its axis 7 mm from the wall
  flap_servo_wallmount           wall mount of the flap servo: MG90S with its large face on the wall, shaft along x and coaxial with the hinge (6.1 mm from the wall), flange holes (+-5, +-20)
  hang_lrod_*_onepiece, flap_plate_80x120_horn   one-piece variants actually used on the real cabinet (link + rod core in one part; flap mounted directly on the servo horn)
Modelled with the nominal MG90S dimensions (body 22.8x12.2x28.5, ear hole spacing 27.8, shaft 5.9 off the body centre); for another servo change the constants at the top and run the script again.
Output: $OUT/stl_v4_devices/*.stl (the cabinet itself, the pickup station and the camera brackets come from safehands/make_stl_v4.py).
"""
import os, sys, numpy as np, trimesh
from trimesh.creation import box, cylinder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'safehands')); from paths import hb_out   # repository-relative paths (see safehands/paths.py)
OUT = hb_out('stl_v4_devices'); os.makedirs(OUT, exist_ok=True)
HOLE_D = 3.4; M2 = 1.9
SV_L, SV_W, SV_H = 22.8, 12.2, 28.5      # MG90S body: length (ear direction) x thickness x height (shaft direction, without the shaft)
SV_EAR = 27.8; SV_OFF = 5.9              # ear hole spacing; offset of the shaft from the body centre (along the long side)
SV_ABOVE_EAR = 4.5                       # height from the ear plane to the body top (shaft side); body height below the ears ~ 24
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
def save(m, name):
    m.export(f'{OUT}/{name}.stl'); print(f'{name:32s} bbox {np.round(m.extents, 1)} mm  watertight={m.is_watertight}')

# ---------- servo hanger of the hanging rods: origin = projection of the servo shaft axis onto the lower roof face, z=0 is the lower roof face, negative is down ----------
def hanger(top_len, top_x0, roof_holes, name):
    """top_len/top_x0: length and start x of the roof flange; roof_holes: (x,y) list of the M3 holes through the roof (relative to the shaft axis).
    The servo shaft points down; the body extends from the ear plane up into the hanger cavity; the ears are fixed below the bottom plate with M2 self-tapping screws."""
    T = 3.0; CAV_H = SV_H - SV_ABOVE_EAR + 1.0          # cavity height: body height above the ears + 1 margin ~ 25
    H = T + CAV_H + T                                    # total height ~ 31
    cx = SV_OFF                                           # body centre relative to the shaft axis (along x)
    top = B(top_len, 30, T, top_x0 + top_len / 2, 0, -T / 2)
    top = top.difference(union([C(HOLE_D / 2, T + 2, x, y, -T / 2) for x, y in roof_holes]))
    bot = B(50, 30, T, 0, 0, -H + T / 2)
    bot = bot.difference(B(SV_L + 0.6, SV_W + 0.6, T + 2, cx, 0, -H + T / 2))            # window where the body passes through the bottom plate
    bot = bot.difference(union([C(M2 / 2, T + 2, cx + s * SV_EAR / 2, 0, -H + T / 2) for s in (-1, 1)]))   # ear holes (M2 self-tapping)
    walls = [B(T, 30, CAV_H, s * (25 - T / 2), 0, -T - CAV_H / 2) for s in (-1, 1)]        # end walls (open along y for the cable)
    m = union([top, bot] + walls)
    save(m, name); return m
hanger(50, -25, [(-15, -5), (-15, 5), (15, -5), (15, 5)], 'hang_servo_hanger_under_roof')          # deep rod: axis (225,105) -> holes (210/240, 100/110)
hanger(115, -25, [(75, -5), (75, 5), (85, -5), (85, 5)], 'hang_servo_hanger_cantilever')         # door rod: axis (105,105) -> holes (180/190, 100/110); cantilever 75
# cantilever reinforcement: roof flange of the door hanger thickened to 5 plus one longitudinal rib
m = union([B(115, 30, 5, -25 + 115 / 2, 0, -2.5), B(90, 6, 10, 0 + 45, 0, -5 - 5)])
m = m.difference(union([C(HOLE_D / 2, 12, x, y, -2.5) for x, y in [(75, -5), (75, 5), (85, -5), (85, 5)]]))
_, _ = None, None
base = trimesh.load(f'{OUT}/hang_servo_hanger_cantilever.stl'); save(union([base, m]), 'hang_servo_hanger_cantilever')

# ---------- links and vertical rods ----------
for L in (80, 100):
    link = B(L + 20, 16, 8, L / 2, 0, 4).difference(union([C(2.6, 12, 0, 0, 4), C(1.7, 12, L, 0, 4)]))   # servo end 5.2 mm (for the horn screw) / rod end M3
    save(link, f'hang_link_{L}mm')
    # (10-13, variant B) link + vertical rod in one piece (collar diameter 20 x 15 below the link, core diameter 10 x 140 downwards; total height 8+15+140=163; use the two-piece version if it does not fit the printer)
    lrod = union([B(L + 20, 16, 8, L / 2, 0, 4), C(10, 15, L, 0, -7.5), C(5, 141, L, 0, -85.5)]).difference(C(2.6, 12, 0, 0, 4))
    save(lrod, f'hang_lrod_{L}mm_onepiece')
post = C(10, 155, 0, 0, 77.5).difference(C(1.7, 30, 0, 0, 148, axis='x')); save(post, 'hang_post_d20x155')
# (10-12) softened version for the real cabinet: the top 15 mm keep diameter 20 for the link, below it a 140 mm core of diameter 10 that takes an EPE foam tube with inner diameter 10 (cut to 140 mm)
post10 = union([C(10, 15, 0, 0, 147.5), C(5, 141, 0, 0, 70.5)]).difference(C(1.7, 30, 0, 0, 148, axis='x')); save(post10, 'hang_post_core_d10x155_foam')

# ---------- flap ----------
plate = union([B(80, 120, 3, 0, 60, 1.5), C(5, 60, -10, 0, 1.5, axis='x')]).difference(C(2.1, 84, 0, 0, 1.5, axis='x'))   # plate + hinge tube (axis along x, at the y=0 edge; 10-12: tube shortened to 60, leaving 20 mm on the servo side for a 25 mm flexible coupling; the hinge bracket on the servo side is dropped, that shaft end is carried by the coupling + servo)
save(plate, 'flap_plate_80x120')
# (10-13, variant B) flap mounted directly on the servo horn (no steel shaft / coupling / hinge brackets): hub 14 x 10 at the +x end of the plate (x 40->50), end face with a slot 22x5.5, 3 deep, for a single-arm horn + centre bore 8 mm, 3 deep; the other end is free
hub = C(7, 10, 45, 0, 1.5, axis='x').difference(union([B(3.2, 5.6, 22, 48.6, 0, 1.5), C(4.1, 3.2, 48.6, 0, 1.5, axis='x')]))
plate_horn = union([B(80, 120, 3, 0, 60, 1.5), C(5, 60, -10, 0, 1.5, axis='x'), hub]); save(plate_horn, 'flap_plate_80x120_horn')
AX = 7.0                                                                                    # distance of the hinge axis from the wall
br = union([B(30, 3, 30, 0, 1.5, 0), B(3, AX + 5 - 3, 16, 0, 3 + (AX + 2) / 2, 0)])         # wall flange 30x30x3 + hinge lug (y from 3 to 12)
br = br.difference(union([C(HOLE_D / 2, 6, sx * 10, 1.5, sz * 10, axis='y') for sx in (-1, 1) for sz in (-1, 1)]))   # four holes +-10 (matching the hole grid)
br = br.difference(C(2.1, 6, 0, AX, 0, axis='x')); save(br, 'flap_hinge_bracket')
# servo wall mount: origin = shaft axis, x axis = servo shaft direction (towards the flap), y = away from the wall, z vertical; the large body face is on the wall (y in [0,12.2]), 3 mm flange around the body
fl = B(40, 3, 60, 0, 1.5, 0).difference(B(SV_H + 0.6, 5, SV_L + 0.6, -SV_H / 2 + SV_ABOVE_EAR, 1.5, 0))             # window where the body passes through the flange (the body is on the negative side of the shaft)
fl = fl.difference(union([C(HOLE_D / 2, 6, sx * 5, 1.5, sz * 20, axis='y') for sx in (-1, 1) for sz in (-1, 1)]))      # flange holes (+-5, +-20)
ears = union([B(3, 10, 8, SV_ABOVE_EAR + 1.5, 3 + 5, sz * SV_EAR / 2) for sz in (-1, 1)])                              # ear seats: the ears are screwed along x with M2
ears = ears.difference(union([C(M2 / 2, 8, SV_ABOVE_EAR + 1.5, 3 + 5, sz * SV_EAR / 2, axis='x') for sz in (-1, 1)]))
save(union([fl, ears]), 'flap_servo_wallmount')
print('DONE', OUT)
