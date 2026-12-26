"""Wrist camera alignment tool (2026-11-16): grabs live colour frames of the wrist D405 and compares the translation of the finger / palm regions with frame 0 of a reference episode (hand open);
the reference edges (red) are overlaid on the live picture and one line with the shifts is printed every 0.5 s. Goal: |dy|,|dx| <= 6 px in both regions.
Usage: python real/piper/wrist_align_live.py --ref $REAL_DATA/<session>/ep_0004.npz [--no-window]
"""
import argparse, time, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wrist_pose_check import REGIONS, gray, best_shift, frame0
ap = argparse.ArgumentParser(); ap.add_argument('--ref', required=True); ap.add_argument('--serial', default=os.environ.get('HB_CAM_WRIST_SERIAL', 'SET_HB_CAM_WRIST_SERIAL')); ap.add_argument('--no-window', action='store_true'); a = ap.parse_args()
ref = frame0(a.ref); R = gray(ref)
import cv2, pyrealsense2 as rs
edges = cv2.Canny(cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY), 80, 160)
p = rs.pipeline(); c = rs.config(); c.enable_device(a.serial); c.enable_stream(rs.stream.color, 640, 360, rs.format.rgb8, 30); p.start(c)
print('[align] running; ref', a.ref, flush=True); t_last = 0
try:
    while True:
        f = p.wait_for_frames(); im = np.asanyarray(f.get_color_frame().get_data()).copy()
        now = time.time()
        if now - t_last >= 0.5:
            t_last = now; G = gray(im); parts = []; ok = True
            for k, (sy, sx) in REGIONS.items():
                cc, dy, dx = best_shift(R[sy, sx], G[sy, sx], rng=40, step=2); parts.append(f'{k} dy{dy:+d} dx{dx:+d} ncc{cc:.2f}'); ok &= max(abs(dy), abs(dx)) <= 6
            line = ('OK   ' if ok else 'ADJ  ') + ' | '.join(parts); print(line, flush=True)
            cv2.imwrite('/tmp/wrist_align_latest.jpg', cv2.cvtColor(np.concatenate([ref, im], axis=1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not a.no_window:
            vis = cv2.cvtColor(im, cv2.COLOR_RGB2BGR); vis[edges > 0] = (0, 0, 255)
            cv2.putText(vis, line, (8, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            big = cv2.resize(vis, (1280, 720)); cv2.imshow('wrist align (red = ref edges)', big)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
finally:
    p.stop()
