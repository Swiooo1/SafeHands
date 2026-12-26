"""Scene alignment (2026-11-23): with the arm at zero and the hand open, compares the pixel shift of the "cabinet region" (without the hand) between the live wrist-camera frame and a reference frame; push the cabinet / pickup station until the shift is zero.
Usage: python real/piper/scene_align_live.py --ref <reference episode or npz with img_wrist>"""
import argparse, time, sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from wrist_pose_check import gray, frame0, best_shift
ap = argparse.ArgumentParser(); ap.add_argument('--ref', required=True); ap.add_argument('--serial', default=os.environ.get('HB_CAM_WRIST_SERIAL', 'SET_HB_CAM_WRIST_SERIAL')); a = ap.parse_args()
import pyrealsense2 as rs
p = rs.pipeline(); c = rs.config(); c.enable_device(a.serial); c.enable_stream(rs.stream.color, 640, 360, rs.format.rgb8, 30); p.start(c)
R = frame0(a.ref); Rg = gray(R); SL = {'cabinet': (slice(150, 360), slice(260, 640)), 'palm': (slice(120, 330), slice(0, 230))}
print('[scene] running; ref', a.ref, flush=True); t_last = 0
while True:
    f = p.wait_for_frames(); im = np.asanyarray(f.get_color_frame().get_data()).copy()
    if time.time() - t_last < 1.0: continue
    t_last = time.time(); G = gray(im); parts = []
    for k, sl in SL.items():
        c_, dy, dx = best_shift(Rg[sl], G[sl], rng=40, step=2); parts.append(f'{k} dy{dy:+d} dx{dx:+d} ncc{c_:.2f}')
    print(' | '.join(parts), flush=True)
    cv2.imwrite('/tmp/scene_align_latest.jpg', cv2.cvtColor(np.concatenate([R, im], axis=1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
