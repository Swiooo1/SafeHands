"""Generate the robosuite assets automatically from the official models (reproducible: edit parameters and rerun):
  - Menagerie agilex_piper/piper.xml -> assets/piper/robot.xml (strip gripper / strip gravcomp / swap in torque actuators / add right_hand)
  - brainco-description revo2_right.xml -> assets/revo2/gripper.xml (11 actuators / grip_site / class names scoped)
Usage: python build_assets.py
Sources: <ROOT>/embodiment_piper/{agilex_piper,brainco-description}
"""
try:
    from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
except ImportError:
    import sys as _sys; _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data
import re, os

HERE = os.path.dirname(os.path.abspath(__file__))
PIPER_SRC = hb_data('embodiment_piper/agilex_piper/piper.xml')
REVO2_SRC = hb_data('embodiment_piper/brainco-description/revo2_system/mjcf/revo2_right.xml')

# -------------------------- PiPER --------------------------
t = open(PIPER_SRC).read()
t = re.sub(r'\n *<option[^/]*/>', '', t)                       # robosuite manages <option> itself
t = re.sub(r'\n *<light[^/]*/>', '', t)
t = re.sub(r'\n *<keyframe>.*?</keyframe>', '', t, flags=re.S)  # 8-dim qpos, no longer applicable
t = re.sub(r'\n *<equality>.*?</equality>', '', t, flags=re.S)  # original gripper coupling
t = re.sub(r'\n *<actuator>.*?</actuator>', '', t, flags=re.S)  # position actuators replaced by torque motors
t = t.replace(' gravcomp="1"', '')            # OSC has its own gravity compensation; double compensation drifts upward
# robosuite's default expander does not support nested classes / childclass -> inline everything, drop the default block
t = re.sub(r'\n *<default>.*?\n  </default>', '', t, flags=re.S)
t = t.replace(' childclass="piper"', '')
t = t.replace(' density="0"', '')   # avoid duplicate attributes after inlining; added uniformly on the next line
t = t.replace('class="visual"', 'type="mesh" contype="0" conaffinity="0" group="1" density="0"')
t = t.replace('class="collision"', 'type="capsule" group="0"')
# Friction per the robosuite UR5e template (0.001/0.01), not Menagerie's 0.3: after Lambda scaling of OSC operational-space torques
# the wrist only gets a few tenths of Nm; frictionloss=0.3 dry friction eats the whole output -> crawling orientation loop (2026-08-20, diagnosed experimentally)
t = re.sub(r'<joint name="joint', '<joint damping="0.001" frictionloss="0.01" armature="0.005" name="joint', t)
# Strip link7/link8 (original two-finger gripper): body blocks + asset mesh declarations
t = re.sub(r'\n *<body name="link7".*?</body>', '', t, flags=re.S)
t = re.sub(r'\n *<body name="link8".*?</body>', '', t, flags=re.S)
t = re.sub(r'\n *<mesh file="link[78]\.stl"/>', '', t)
# Give implicitly named meshes an explicit name (robosuite's prefixing only recognizes explicit names); make paths explicit (robosuite ignores meshdir)
t = re.sub(r'<mesh file="([^."]+)\.(obj|stl)"/>', r'<mesh name="\1" file="\1.\2"/>', t)
t = t.replace(' meshdir="assets"', '')
t = re.sub(r'(<mesh name="[^"]+" file=")', r'\1assets/', t)
# Rename the root body to base + attach the right_center site (robosuite convention)
t = t.replace('<exclude body1="base_link" body2="link1"/>', '<exclude body1="base" body2="link1"/>')
t = t.replace('<body name="base_link">',
              '<body name="base">\n'
              '      <site name="right_center" pos="0 0 0" size="0.01" rgba="1 0.3 0.3 0" group="1"/>')
# -- link6 mesh trim: Menagerie merged the original gripper motor housing (two side bosses, z 0.04-0.067) into link6.stl;
#    stripping the gripper must also cut the housing; the wrist cylinder goes up to z~0.021 (true flange face) --
import struct as _st
_p6 = os.path.join(HERE, 'assets/piper/assets/link6.stl')
with open(_p6, 'rb') as _f:
    _f.read(80); _n = _st.unpack('<I', _f.read(4))[0]
    _raw = _f.read(_n * 50)
import numpy as _np
_d = _np.frombuffer(_raw, dtype=_np.uint8).reshape(_n, 50)
_tris = _d[:, 12:48].copy().view('<f4').reshape(_n, 3, 3)
_keep = (_tris[:, :, 2] <= 0.035).all(axis=1)          # keep only triangles with all three vertices below the flange
_out = _d[_keep].tobytes()
with open(os.path.join(HERE, 'assets/piper/assets/link6_trim.stl'), 'wb') as _f:
    _f.write(b'\0' * 80); _f.write(_st.pack('<I', int(_keep.sum()))); _f.write(_out)
print(f"link6 housing trim: {_n} -> {int(_keep.sum())} triangles")
t = t.replace('<mesh name="link6" file="assets/link6.stl"/>', '<mesh name="link6" file="assets/link6_trim.stl"/>')

# Attach right_hand at the true link6 flange face (0.021 + 2mm gap; 0.135 is the original gripper finger-root mount and would float) + wrist camera
RIGHT_HAND = '''                  <body name="right_hand" pos="0 0 0.023">
                    <inertial pos="0 0 0" mass="0.001" diaginertia="1e-06 1e-06 1e-06"/>
                    <camera mode="fixed" name="eye_in_hand" pos="0.05 0 0" quat="0 0.707108 0.707108 0" fovy="75"/>
                  </body>
'''
t = t.replace('                  <geom quat="0.707105 0 0 0.707108" mesh="link6" type="capsule" group="0"/>\n',
              '                  <geom quat="0.707105 0 0 0.707108" mesh="link6" type="capsule" group="0"/>\n' + RIGHT_HAND)
# Torque actuators (for OSC): big joints +-100 (Menagerie forcerange), wrist tightened
ACT = '''
  <actuator>
    <motor ctrllimited="true" ctrlrange="-100 100" joint="joint1" name="torq_j1"/>
    <motor ctrllimited="true" ctrlrange="-100 100" joint="joint2" name="torq_j2"/>
    <motor ctrllimited="true" ctrlrange="-100 100" joint="joint3" name="torq_j3"/>
    <motor ctrllimited="true" ctrlrange="-50 50" joint="joint4" name="torq_j4"/>
    <motor ctrllimited="true" ctrlrange="-20 20" joint="joint5" name="torq_j5"/>
    <motor ctrllimited="true" ctrlrange="-20 20" joint="joint6" name="torq_j6"/>
  </actuator>
</mujoco>'''
t = t.replace('</mujoco>', ACT)
assert 'link7' not in t and 'gravcomp' not in t and 'right_hand' in t
out = os.path.join(HERE, 'assets/piper/robot.xml')
open(out, 'w').write(t); print('wrote', out)

# -------------------------- Revo2 --------------------------
t = open(REVO2_SRC).read()
t = re.sub(r'\n *<option[^/]*/>', '', t)
t = t.replace('../meshes/hands/visual/right/', 'meshes/visual/')
t = t.replace('../meshes/hands/collision/right/', 'meshes/collision/')
# robosuite's default expander does not support nesting / childclass -> drop the default block, inline everything
t = re.sub(r'\n  <default>.*?\n  </default>', '', t, flags=re.S)
t = t.replace('class="visual"', 'type="mesh" contype="0" conaffinity="0" group="1"')
t = t.replace('class="collision"', 'type="mesh" group="0" condim="6" friction="8 0.4 0.02" solref="0.02 1"')
t = t.replace('<joint name="right_', '<joint damping="0.6" armature="0.001" name="right_')
# robosuite gripper wrapper: root body + ft_frame + eef/grip_site (pinch center, FK-measured (0.055,0.03,0.09))
t = t.replace('  <worldbody>\n    <body name="right_hand_base_link">',
'''  <worldbody>
    <body name="right_gripper" quat="0.3949 0 0 -0.9187">
      <!-- mounting yaw = Rz(-133.5 deg) (calibrated experimentally 2026-08-20): at the home configuration the pinch axis aligns with world +Y (residual 0.6 deg),
           so q6 keeps alignment without winding up -- otherwise the yaw servo winds q6 to ~-2.7 and the joint limit blocks Y translation -->
      <site name="ft_frame" pos="0 0 0" size="0.01" rgba="1 0 0 0" type="sphere" group="1"/>
      <body name="eef" pos="0.066 0.033 0.091" quat="0.9824 0 0 -0.1865">
        <!-- pinch frame (FK-measured 2026-08-20, pre-closed norm -0.2 state): pos = midpoint between thumb tip and four-finger midpoint;
             quat = Rz(-21.5 deg) so the eef Y axis = true pinch axis (thumb tip offset +x relative to the fingers, axis tilted ~21.5 deg toward +Y) -->
        <site name="grip_site" pos="0 0 0" size="0.01" rgba="1 0 0 0.5" type="sphere" group="1"/>
        <site name="grip_site_cylinder" pos="0 0 0" size="0.005 10" rgba="0 1 0 0.3" type="cylinder" group="1"/>
      </body>
      <body name="right_hand_base_link">''')
t = t.replace('''    </body>
  </worldbody>''',
'''    </body>
    </body>
  </worldbody>''')
# Torque mode (decided 2026-08-20, = real-hand current mode): all flexion as motor, grip force constant and does not vanish with geometric drift; thumb rotation stays a position preset
# Old scheme (11 position actuators: range = joint range (four-finger distal 1.63 ~= proximal 1.41x1.155, same normalized value reproduces the official mimic coupling); four-finger force cap lowered to the thumb's 1.1Nm (official +-2): symmetric light pinch, an asymmetric hard push knocks the piece over (measured 2026-08-20)
ACT = '''
  <actuator>
    <position name="thumb_meta" joint="right_thumb_metacarpal_joint" ctrllimited="true" ctrlrange="0 1.57" kp="2" forcelimited="true" forcerange="-0.5 0.5"/>
    <motor name="thumb_prox" joint="right_thumb_proximal_joint" ctrllimited="true" ctrlrange="-1.1 1.1"/>
    <motor name="thumb_dist" joint="right_thumb_distal_joint" ctrllimited="true" ctrlrange="-0.4 0.4"/>
    <motor name="index_prox" joint="right_index_proximal_joint" ctrllimited="true" ctrlrange="-1.5 1.5"/>
    <position name="index_dist" joint="right_index_distal_joint" ctrllimited="true" ctrlrange="0 1.63" kp="3" forcelimited="true" forcerange="-0.6 0.6"/>
    <motor name="middle_prox" joint="right_middle_proximal_joint" ctrllimited="true" ctrlrange="-1.5 1.5"/>
    <position name="middle_dist" joint="right_middle_distal_joint" ctrllimited="true" ctrlrange="0 1.63" kp="3" forcelimited="true" forcerange="-0.6 0.6"/>
    <motor name="ring_prox" joint="right_ring_proximal_joint" ctrllimited="true" ctrlrange="-1.5 1.5"/>
    <position name="ring_dist" joint="right_ring_distal_joint" ctrllimited="true" ctrlrange="0 1.63" kp="3" forcelimited="true" forcerange="-0.6 0.6"/>
    <motor name="pinky_prox" joint="right_pinky_proximal_joint" ctrllimited="true" ctrlrange="-1.5 1.5"/>
    <position name="pinky_dist" joint="right_pinky_distal_joint" ctrllimited="true" ctrlrange="0 1.63" kp="3" forcelimited="true" forcerange="-0.6 0.6"/>
  </actuator>
  <sensor>
    <force name="force_ee" site="ft_frame"/>
    <torque name="torque_ee" site="ft_frame"/>
  </sensor>
</mujoco>'''
t = t.replace('</mujoco>', ACT)
assert t.count('<motor name=') == 6 and t.count('<position') == 5 and 'grip_site' in t
out = os.path.join(HERE, 'assets/revo2/gripper.xml')
open(out, 'w').write(t); print('wrote', out)
