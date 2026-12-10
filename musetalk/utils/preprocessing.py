"""macOS / Apple Silicon preprocessing (fast path).

The original pipeline relies on DWPose (mmpose/mmcv) to refine the face box with
68 facial landmarks, which does not build on arm64 macOS. This drop-in replacement:

1. uses the SFD face detector bundled with this repo to obtain the face box;
2. expands the box slightly upwards so the forehead is included;
3. detects on every ``detect_step`` frames at ``detect_scale`` resolution and
   reconstructs the per-frame boxes by linear interpolation;
4. interpolates over any missed detection (no placeholder boxes are emitted);
5. refines the box with dense detections over fast-motion segments, so the
   crop keeps up with head turns instead of lagging behind them;
6. applies a motion-adaptive temporal median filter to remove per-frame jitter
   without smearing the box while the head is rotating.
"""
import pickle

import numpy as np
import cv2
from tqdm import tqdm
from face_detection import FaceAlignment, LandmarksType

coord_placeholder = (0.0, 0.0, 0.0, 0.0)

# The bundled SFD detector only accepts cpu/cuda.
fa = FaceAlignment(LandmarksType._2D, flip_input=False, device="cpu")

# Measured on Apple Silicon: single-image calls are faster than batched ones.
DET_BATCH = 1
DET_STEP = 3      # detect every N frames, interpolate the rest
DET_SCALE = 0.5   # run detection at half resolution, then map the box back
MOTION_THR = 0.02 # box motion (fraction of face width per frame) that counts as a turn
MOTION_RADIUS = 4 # frames re-detected on each side of a fast-motion segment
SMOOTH_K_SLOW = 5 # median window for static segments
SMOOTH_K_FAST = 3 # shorter window used while the head is moving


def read_imgs(img_list):
    frames = []
    print("reading images...")
    for img_path in tqdm(img_list):
        frames.append(cv2.imread(img_path))
    return frames


def _expand_box(box, frame_shape, bbox_shift=0, top_ratio=0.10):
    """Expand the detected box upwards and clamp it inside the frame."""
    x1, y1, x2, y2 = [float(v) for v in box]
    h, w = frame_shape[:2]
    bh = y2 - y1
    y1 = max(0.0, y1 - bh * top_ratio + bbox_shift)
    return (int(round(max(0, x1))), int(round(y1)), int(round(min(w, x2))), int(round(min(h, y2))))


def _detect_batch(frames, idxs, shift):
    """Detect faces for the given frame indices.

    Detection runs on downscaled frames (DET_SCALE) and the resulting box is
    scaled back to the original resolution. Returns {frame_index: box or None}.
    """
    out = {}
    for i in idxs:
        frame = frames[i]
        small = cv2.resize(frame, None, fx=DET_SCALE, fy=DET_SCALE, interpolation=cv2.INTER_AREA)
        dets = fa.get_detections_for_batch(np.asarray([small]))
        det = dets[0] if dets else None
        if det is None:
            out[i] = None
        else:
            box = [v / DET_SCALE for v in det]
            out[i] = _expand_box(box, frame.shape, shift)
    return out


def _fill_and_interp(known, n):
    """Interpolate sparse detections into one box per frame.

    The first and last frames are extended with the nearest valid box, so the
    returned list always covers ``range(n)`` and never contains placeholders.
    """
    keys = sorted(known.keys())
    if not keys:
        raise RuntimeError("No face detected in this clip; cannot drive the lips.")
    arr = np.array([known[k] for k in keys], dtype=np.float32)
    pos = np.array(keys, dtype=np.float32)
    xs = np.arange(n, dtype=np.float32)
    coords = []
    for c in range(4):
        vals = np.interp(xs, pos, arr[:, c])
        coords.append(vals)
    stacked = np.stack(coords, axis=1)
    return [(int(round(a)), int(round(b)), int(round(c)), int(round(d))) for a, b, c, d in stacked]


def _motion(coords):
    """Per-frame box motion, normalised by the face width.

    Returns an array whose i-th entry is the centre displacement between frame
    i-1 and frame i divided by the box width, i.e. roughly "how many face
    widths per frame the head is travelling".
    """
    arr = np.array(coords, dtype=np.float32)
    cx = (arr[:, 0] + arr[:, 2]) / 2.0
    cy = (arr[:, 1] + arr[:, 3]) / 2.0
    width = np.maximum(arr[:, 2] - arr[:, 0], 1.0)
    disp = np.zeros(len(arr), dtype=np.float32)
    disp[1:] = np.hypot(np.diff(cx), np.diff(cy))
    # Box size changes (zoom in/out) also shift the jaw, so fold them in.
    height = np.maximum(arr[:, 3] - arr[:, 1], 1.0)
    size = np.zeros(len(arr), dtype=np.float32)
    size[1:] = np.abs(np.diff(height)) / height[1:]
    return np.maximum(disp / width, size)


def _smooth(coords, k=SMOOTH_K_SLOW, motion=None, thr=MOTION_THR):
    """Motion-adaptive temporal median filter over the box coordinates.

    A long window removes jitter on static frames, but it also makes the box
    trail the face during quick head turns, which shows up as a mouth that no
    longer sits on the lips. Fast frames therefore use a shorter window.
    """
    if not coords:
        return coords
    arr = np.array(coords, dtype=np.float32)
    n = len(arr)
    if motion is None:
        motion = np.zeros(n, dtype=np.float32)
    out = np.empty_like(arr)
    for i in range(n):
        k_i = SMOOTH_K_FAST if motion[i] > thr else k
        pad = k_i // 2
        lo, hi = i - pad, i + pad + 1
        window = arr[max(lo, 0):min(hi, n)]
        # Mirror the edges so short clips still get a full window.
        window = np.pad(window, ((max(0, -lo), max(0, hi - n)), (0, 0)), mode="edge")
        out[i] = np.median(window, axis=0)
    return [tuple(int(round(v)) for v in row) for row in out]


def get_bbox_range(img_list, upperbondrange=0):
    print("bbox_shift: SFD detection + interpolation + temporal smoothing (no DWPose range stats)")
    return "sfd mode"


def get_landmark_and_bbox(img_list, upperbondrange=0, detect_step=DET_STEP):
    frames = read_imgs(img_list)
    n = len(frames)
    idxs = list(range(0, n, detect_step))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    print(f"Detecting faces with SFD (batch={DET_BATCH}, step={detect_step}, scale={DET_SCALE})...")
    dets = {}
    chunk = DET_BATCH * 4
    for start in range(0, len(idxs), chunk):
        part = idxs[start:start + chunk]
        dets.update(_detect_batch(frames, part, upperbondrange))
        print(f"  detected {min(start + chunk, len(idxs))}/{len(idxs)}", flush=True)

    known = {i: b for i, b in dets.items() if b is not None}
    missing = len(dets) - len(known)
    coords_list = _fill_and_interp(known, n)

    # Dense refinement pass: interpolated boxes lag behind a rotating head, so
    # the frames around a turn are re-detected instead of interpolated.
    motion = _motion(coords_list)
    fast_frames = np.where(motion > MOTION_THR)[0]
    refined = 0
    if len(fast_frames):
        dense = set()
        for i in fast_frames:
            lo = max(0, int(i) - MOTION_RADIUS)
            hi = min(n, int(i) + MOTION_RADIUS + 1)
            dense.update(range(lo, hi))
        dense = sorted(dense - set(known.keys()))
        if dense:
            print(f"  refining {len(dense)} frames around {len(fast_frames)} fast-motion frames", flush=True)
            extra = _detect_batch(frames, dense, upperbondrange)
            known.update({i: b for i, b in extra.items() if b is not None})
            coords_list = _fill_and_interp(known, n)
            motion = _motion(coords_list)
            refined = len(dense)
    coords_list = _smooth(coords_list, motion=motion, thr=MOTION_THR)
    fast = int(np.sum(motion > MOTION_THR))

    print(f"Total frame:「{n}」 sampled={len(idxs)} missed={missing} refined={refined} "
          f"fast_frames={fast} (interpolated) bbox_shift={upperbondrange}")
    return coords_list, frames


if __name__ == "__main__":
    img_list = ["./results/lyria/00000.png"]
    coords_list, full_frames = get_landmark_and_bbox(img_list)
    with open("./coord_face.pkl", "wb") as f:
        pickle.dump(coords_list, f)
    print(coords_list)
