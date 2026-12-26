"""Wrist camera pose check (2026-11-16). Frame 0 of every episode has the same hand posture (open), so fingers / palm must not move in the image relative to the camera;
an integer-pixel translation search is run on the finger region and the palm region against frame 0 of a reference episode and reports the shift (row, column) and the correlation. A shift > 6 px means the camera moved relative to the hand; such data must not be mixed in one training set.
Usage:
  python real/piper/wrist_pose_check.py --ref $REAL_DATA/<session>/ep_0000.npz $REAL_DATA/<session>/ep_*.npz
  python real/piper/wrist_pose_check.py --ref $REAL_DATA/<session>/ep_0000.npz --live        # grab one frame while the camera is idle (hand must be open)
"""
import argparse, glob, sys, os, numpy as np
from PIL import Image
REGIONS = {'fingers': (slice(0, 180), slice(230, 640)), 'palm': (slice(120, 330), slice(0, 230))}
def gray(im): return np.asarray(Image.fromarray(im).convert('L'), dtype=float)
def ncc(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum()); return float((a * b).sum() / d) if d > 0 else 0.0
def best_shift(R, G, rng=60, step=2):
    best = (-1.0, 0, 0); H, W = R.shape
    for dy in range(-rng, rng + 1, step):
        for dx in range(-rng, rng + 1, step):
            A = R[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]; B = G[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
            best = max(best, (ncc(A, B), dy, dx))
    return best
def frame0(path): return np.load(path, allow_pickle=True)['img_wrist'][0]
def live_frame(serial=os.environ.get('HB_CAM_WRIST_SERIAL', 'SET_HB_CAM_WRIST_SERIAL')):
    import pyrealsense2 as rs, time
    p = rs.pipeline(); c = rs.config(); c.enable_device(serial); c.enable_stream(rs.stream.color, 640, 360, rs.format.rgb8, 30); p.start(c)
    for _ in range(15): f = p.wait_for_frames()
    im = np.asanyarray(f.get_color_frame().get_data()).copy(); p.stop(); return im
def report(name, R, G, thr):
    out, bad = [], False
    for k, (sy, sx) in REGIONS.items():
        c, dy, dx = best_shift(R[sy, sx], G[sy, sx]); out.append(f'{k} ({dy:+d},{dx:+d}) ncc {c:.2f}'); bad |= max(abs(dy), abs(dx)) > (thr if k == 'fingers' else 2 * thr)   # the palm region includes thumb posture differences, so its threshold is doubled
    print(f"{'DRIFT' if bad else 'OK  '} {name}: " + ' | '.join(out)); return bad
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--ref', required=True); ap.add_argument('--live', action='store_true'); ap.add_argument('--thr', type=int, default=6); ap.add_argument('eps', nargs='*')
    a = ap.parse_args(); R = gray(frame0(a.ref)); anybad = False
    for pat in a.eps:
        for f in sorted(glob.glob(pat)): anybad |= report(f, R, gray(frame0(f)), a.thr)
    if a.live: anybad |= report('live', R, gray(live_frame()), a.thr)
    sys.exit(1 if anybad else 0)
