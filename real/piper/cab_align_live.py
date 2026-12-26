"""In-cabinet camera alignment (2026-11-27): compares rotation / translation of the live frame with a reference frame (first frame of the baseline session); turn the camera bracket until both are zero.
Prints one line per second: ORB similarity transform (rotation deg, scale, translation px) + overall shift of the rail region; also writes a jpg (--out; left reference, middle live, right overlay: reference edges green / live edges red).
Usage: python real/piper/cab_align_live.py --ref $REAL_LOG/vla_<run>.mp4   (ref = mp4, the left half of its first frame is used; or a jpg)"""
import argparse, time, sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from wrist_pose_check import gray, best_shift
ap = argparse.ArgumentParser(); ap.add_argument('--ref', required=True); ap.add_argument('--serial', default=os.environ.get('HB_CAM_CAB_SERIAL', 'SET_HB_CAM_CAB_SERIAL')); ap.add_argument('--out', default='/tmp/cab_align_latest.jpg'); a = ap.parse_args()
if a.ref.endswith('.mp4'): cap = cv2.VideoCapture(a.ref); ok, f0 = cap.read(); R = cv2.cvtColor(f0[:, :640], cv2.COLOR_BGR2RGB)
else: R = cv2.cvtColor(cv2.imread(a.ref), cv2.COLOR_BGR2RGB)[:, :640]
import pyrealsense2 as rs
p = rs.pipeline(); c = rs.config(); c.enable_device(a.serial); c.enable_stream(rs.stream.color, 640, 360, rs.format.rgb8, 30); p.start(c)
orb = cv2.ORB_create(3000); g0 = cv2.cvtColor(R, cv2.COLOR_RGB2GRAY); k0, d0 = orb.detectAndCompute(g0, None); e0 = cv2.Canny(g0, 60, 160)
ys, xs = slice(60, 330), slice(120, 560); print('[cab] running; ref', a.ref, flush=True); t_last = 0
while True:
    f = p.wait_for_frames(); im = np.asanyarray(f.get_color_frame().get_data()).copy()
    if time.time() - t_last < 1.0: continue
    t_last = time.time(); g1 = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY); k1, d1 = orb.detectAndCompute(g1, None); msg = ''
    if d1 is not None and len(k1) > 20:
        m = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1), key=lambda x: x.distance)[:400]
        if len(m) >= 12:
            p0 = np.float32([k0[q.queryIdx].pt for q in m]); p1 = np.float32([k1[q.trainIdx].pt for q in m]); M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=4)
            if M is not None: msg = f'rot {np.degrees(np.arctan2(M[1, 0], M[0, 0])):+.1f} deg scale {np.hypot(M[0, 0], M[1, 0]):.3f} shift dx {M[0, 2]:+.0f} dy {M[1, 2]:+.0f} px (inliers {int(inl.sum())})'
    c_, dy, dx = best_shift(gray(R[ys, xs]), gray(im[ys, xs]), rng=60, step=3); line = f'{msg} | rail region dy {dy:+d} dx {dx:+d} ncc {c_:.2f}'
    print(line, flush=True)
    e1 = cv2.Canny(g1, 60, 160); ov = cv2.cvtColor(g1 // 2, cv2.COLOR_GRAY2RGB); ov[e0 > 0] = (0, 255, 0); ov[e1 > 0] = (255, 0, 0)
    out = np.concatenate([R, im, ov], 1); cv2.putText(out, line, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
    cv2.imwrite(a.out, cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
