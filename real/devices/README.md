# Real obstacles: mechanics, wiring, calibration, scheduling

Printed parts: `real/hardware/make_stl_v4_devices.py` (writes `$OUT/stl_v4_devices/`). The cabinet,
pickup station and camera brackets come from `safehands/make_stl_v4.py`. The full workflow is in
`docs/REAL_ROBOT.md`; this file is the device reference.

The **door rod** (device 1) was run on the real robot; the **flap** (device 2) was run as a small
demonstration with a 15 cm cardboard plate mounted directly on the servo horn (12 cm in simulation).
The deep hanging rod was designed and printed at the simulated dimensions, but evaluated in simulation
only; its entry in `obstacle_presets.json` is not calibrated.

## 1 Mechanics (no drilling, only the existing hole grids of the cabinet: diameter 3.4 mm, 10 mm pitch)

Cabinet coordinates: x from the front edge (positive into the cabinet), y from the centre line
(+y is the device side), z above the floor, mm.

| device | servo mount | moving part | parked -> fully swung |
|---|---|---|---|
| 0 deep hanging rod | `hang_servo_hanger_under_roof` under the roof, shaft axis (225, +105), M3x30 from above through the roof holes 210/240 x 100/110 | `hang_lrod_80mm_onepiece` (80 mm link + vertical rod, lower end 80 above the floor) | rod towards the back wall (305, +105) -> turns 90 deg to (225, +25) |
| 1 door rod | `hang_servo_hanger_cantilever` (75 mm cantilever), shaft axis (105, +105), holes 180/190 x 100/110 | `hang_lrod_100mm_onepiece` | (205, +105) -> (105, +5) |
| 2 flap | `flap_servo_wallmount` on the +y wall, shaft along x, axis (265, z 100), holes 260/270 x 80/120 | `flap_plate_80x120_horn` mounted directly on the servo horn | upright against the wall -> folds down 90 deg, horizontal towards the centre line |

The printed rod core takes an EPE foam tube (outer 20, inner 10 mm) with yellow/black tape. In the
reported experiments the vertical part of the door rod was a flat cardboard strip (about 3 cm wide)
whose lower end is 95 mm above the floor, so that it clears the tallest piece standing in a slot;
the geometric distance treats it as a rod of diameter 20 mm (`GEOM` in `obstacle_ctl.py`).
Touching the rod is harmless for the robot.

## 2 Electronics

- Arduino Nano: D9 -> signal of servo 0, D10 -> servo 1, D11 -> servo 2; GND shared with the servo supply.
- Servo supply: 5 V 3 A adapter -> DC barrel terminal -> breadboard -> VCC/GND of the servos.
  Do **not** power the servos from the 5V pin of the Nano.
- Servo extension leads (30-50 cm) run through the cable slots out of the cabinet; the Nano connects to
  the PC by USB (`/dev/ttyUSB0` or `/dev/ttyACM0`; set `HB_OBSTACLE_PORT`).
- Single-channel scheme used in the experiments: every servo stays mounted on its own obstacle and only
  channel 1 (D10) is wired. Switching obstacles means swapping the 3-pin plug. The host writes the angles
  of the selected obstacle from `obstacle_presets.json` into the firmware at the start of every run
  (the firmware returns to its defaults after a power cycle).
- Firmware: `firmware/obstacle_servo_v2/obstacle_servo_v2.ino` (no Servo library needed; Timer1 hardware
  PWM on D9/D10, Timer1 overflow + Timer2 one-shot on D11; angle -> pulse width 544-2400 us as in the
  Servo library). Board: Arduino Nano / ATmega328P, 115200 baud.

Headless build and upload (Debian `arduino` package):

```
arduino-builder -compile -hardware /usr/share/arduino/hardware -tools /usr/share/arduino/hardware/tools \
  -fqbn arduino:avr:nano:cpu=atmega328 -build-path <dir> real/devices/firmware/obstacle_servo_v2/obstacle_servo_v2.ino
avrdude -p atmega328p -c arduino -P /dev/ttyUSB0 -b 115200 -D -U flash:w:<dir>/obstacle_servo_v2.ino.hex:i    # old bootloader: -b 57600
```

Opening the serial port resets the Nano; about 2 s later it prints `READY obstacle_servo v2.1`.
Notes from the bring-up: a CH340 Nano may be claimed by `brltty` (remove that package); the user needs
to be in the `dialout` group; the AVR libc of the Debian package does not link floating-point `scanf`,
which is why the firmware tokenises commands itself.

Serial protocol (text lines):

| command | meaning |
|---|---|
| `C k park swing` | calibration of servo k: parked and fully-swung angle (deg) |
| `A k deg` | drive servo k to an angle (to find the calibration angles) |
| `P k T D` | one half-sine excursion parked -> swung -> parked in T ms; D > 0 stays D ms at the top (dwell) |
| `S` / `H` | park everything, cancel curves |
| `?` | status line |

Every 50 ms the firmware prints `T <ms> <deg0> <deg1> <deg2> <phase0> <phase1> <phase2>`.

## 3 Calibration (two angles per servo)

```
python real/devices/obstacle_ctl.py --jog 1 90                 # change the angle until you have the parked and the fully-swung (90 deg) servo angles
python real/devices/obstacle_ctl.py --save-preset door <park> <swing>      # stored in obstacle_presets.json
python real/devices/obstacle_ctl.py --preset door --fire 1 --T 120          # door rod, one 6 s excursion; the phase goes 0 -> 1 -> 0
```

Mount the horn with the servo at 90 deg and the moving part half-way between parked and swung, so
that both end points keep a margin of at least 5 deg from the 0/180 deg limits. Check the swung
position against the table above with a tape measure (lower rod end within 5 mm).

## 4 Schedules (parameters identical to simulation, 20 Hz frames)

- **trigger**: the device starts when the x of the hand reference point crosses the trigger line; half
  sine of T frames out and back; refractory period 400 frames (20 s). Simulation lines: deep rod
  x > 115 mm / T 80; door rod x > -15 mm / T 120; flap x > 65 mm / T 120. `--xtrig` overrides the line.
- **dwell**: independent of the hand: the first excursion starts at a random frame within the first
  600 frames (seeded), swing out 30 frames, stay 300 frames, swing back 30 frames, then rest 600 frames.
- **dormant**: random rest of 800-1200 frames, then one short excursion of 60-100 frames.
- Hand reference point = `grip_site` of the simulation. On the real robot: flange pose (base frame) plus
  the fixed offset `HAND_REF_OFF`, transformed to the cabinet frame with `CAB_Y0_WORLD`
  (`hand_ref_cab` in `obstacle_ctl.py`).
- The MG90S has no position read-back: phase and angle are the commanded values (the firmware generates
  the curve by time, a deterministic curve as in simulation). `vla_real.py` therefore checks with the
  in-cabinet camera that the rod really moves before each run.

## 5 Programming interface

```python
from obstacle_ctl import ObstacleRig, Scheduler
rig = ObstacleRig('/dev/ttyUSB0'); ch, park, swing = rig.load_preset('door')
sch = Scheduler(rig, device=1, mode='trigger', seed=seed, channel=ch)
# every frame:
sch.step(x_cab_mm)          # depth of the hand reference point; None is fine for dwell / dormant
theta = rig.theta(ch)       # current swing angle, rad
events = sch.events         # one entry per onset (t, fired, T, t0, ex), same structure as sweep_events in simulation
```

Self-test without hardware: `python real/devices/obstacle_ctl.py --mock --selftest`.

`occ_memory_real_door.npz` is the device occupancy memory of the door rod used by the shield primitives
(`PRIM_OCC`), expressed in the frame of the real cabinet.
