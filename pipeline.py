"""
Shared CTC cell-tracking pipeline.

Covers
------
  make_gt_video()          – ground-truth visualisation (GT/TRA + ST/SEG)
  run_deepsort()           – Deep SORT tracker (detections from ST/SEG patches)
  build_res_dir()          – write CTC RES format (mask*.tif + res_track.txt)
  render_deepsort_video()  – coloured-contour result video from RES masks
  evaluate_ctc()           – DET / SEG / TRA via py-ctcmetrics

Expected dataset layout (CTC standard, flat):
  <dataset_dir>/
      01/           t000.tif  t001.tif  …
      01_GT/TRA/    man_track.txt  man_track000.tif  …
      01_ST/SEG/    man_seg000.tif  …
      01_RES/       <- written by build_res_dir()
      01_DET/       <- detections cache written by run_deepsort()
      02/  …        (same structure for sequence 02)
"""

import sys
import numpy as np
import tifffile
import cv2
from pathlib import Path
from collections import defaultdict

# -- locate the deep_sort package relative to this file -----------------------
_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "deep_sort"))

from application_util import preprocessing
from deep_sort import nn_matching
from deep_sort.detection import Detection
from deep_sort.tracker import Tracker

# -- tracker hyper-parameters --------------------------------------------------
MIN_CONFIDENCE   = 0.3
NMS_MAX_OVERLAP  = 1.0
MAX_COSINE_DIST  = 0.5
NN_BUDGET        = 100
PATCH_W, PATCH_H = 16, 8      # -> 128-dim appearance feature

# -- video settings -------------------------------------------------------------
FPS           = 10
CONTOUR_WIDTH = 2
LABEL_SCALE   = 0.38


# ══════════════════════════════════════════════════════════════════════════════
# Shared utilities
# ══════════════════════════════════════════════════════════════════════════════

def to_uint8(img: np.ndarray) -> np.ndarray:
    """Stretch any dtype image to uint8 [0, 255]."""
    img = img.astype(np.float32)
    lo, hi = img.min(), img.max()
    if hi > lo:
        img = (img - lo) / (hi - lo) * 255.0
    return img.clip(0, 255).astype(np.uint8)


def cell_color_map(cell_ids) -> dict:
    """Golden-angle HSV -> BGR colour per cell ID (consistent, visually distinct)."""
    colors = {}
    for cid in cell_ids:
        hue = (cid * 137.508) % 360
        h   = hue / 360.0
        hi  = int(h * 6);  f = h * 6 - hi
        p, q, t = 0.0, 1.0 - f, f
        hi %= 6
        if   hi == 0: r, g, b = 1.0, t,   p
        elif hi == 1: r, g, b = q,   1.0, p
        elif hi == 2: r, g, b = p,   1.0, t
        elif hi == 3: r, g, b = p,   q,   1.0
        elif hi == 4: r, g, b = t,   p,   1.0
        else:         r, g, b = 1.0, p,   q
        colors[cid] = (int(b * 255), int(g * 255), int(r * 255))  # BGR
    return colors


def load_track_txt(path: Path) -> dict:
    """Parse man_track.txt -> {cell_id: (start_frame, end_frame, parent_id)}."""
    tracks = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 4:
                cid, s, e, p = map(int, parts)
                tracks[cid] = (s, e, p)
    return tracks


def match_seg_to_tra(seg_mask: np.ndarray, tra_mask: np.ndarray) -> dict:
    """Max-overlap matching: {seg_label -> tra_id}."""
    mapping = {}
    for seg_id in np.unique(seg_mask):
        if seg_id == 0:
            continue
        region = tra_mask[seg_mask == seg_id]
        region = region[region != 0]
        if region.size == 0:
            continue
        tra_id = int(np.bincount(region).argmax())
        if tra_id != 0:
            mapping[int(seg_id)] = tra_id
    return mapping


def patch_feature(gray: np.ndarray, x, y, w, h) -> np.ndarray:
    """Crop cell region -> resize to PATCH_H×PATCH_W -> L2-normalise -> flatten (128-dim)."""
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros(PATCH_H * PATCH_W, dtype=np.float32)
    crop = cv2.resize(crop, (PATCH_W, PATCH_H)).astype(np.float32)
    n = np.linalg.norm(crop)
    if n > 0:
        crop /= n
    return crop.flatten()


def bbox_iou(b1, b2) -> float:
    """Intersection-over-Union of two (x, y, w, h) bounding boxes."""
    x1 = max(b1[0], b2[0]);  y1 = max(b1[1], b2[1])
    x2 = min(b1[0]+b1[2], b2[0]+b2[2])
    y2 = min(b1[1]+b1[3], b2[1]+b2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    if inter == 0:
        return 0.0
    union = b1[2]*b1[3] + b2[2]*b2[3] - inter
    return inter / union if union > 0 else 0.0


def _stamp_frame(canvas: np.ndarray, frame_idx: int):
    """Overlay 't = NNN' counter in the top-left corner."""
    text = f"t = {frame_idx:03d}"
    cv2.putText(canvas, text, (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, text, (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════════════════════
# Task 1 – Ground-truth visualisation video
# ══════════════════════════════════════════════════════════════════════════════

def make_gt_video(dataset_dir: Path, seq: str, out_path: Path):
    """
    Render a ground-truth tracking video.

    Contour colour  = GT/TRA cell ID (consistent across all frames).
    Boundary shape  = ST/SEG mask (accurate segmentation outlines).
    Cyan ring       = cells that divide in this frame.
    """
    img_dir   = dataset_dir / seq
    tra_dir   = dataset_dir / f"{seq}_GT" / "TRA"
    seg_dir   = dataset_dir / f"{seq}_ST"  / "SEG"
    track_txt = tra_dir / "man_track.txt"

    tracks = load_track_txt(track_txt)
    colors = cell_color_map(list(tracks.keys()))

    img_files = sorted(img_dir.glob("t*.tif"))
    if not img_files:
        print(f"  [gt_video] ERROR: no images found in {img_dir}")
        return

    n     = len(img_files)
    first = tifffile.imread(str(img_files[0]))
    h, w  = first.shape[-2], first.shape[-1]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, FPS, (w, h))

    for i, img_path in enumerate(img_files):
        raw = tifffile.imread(str(img_path))
        if raw.ndim == 3:
            raw = raw[0]
        canvas = cv2.cvtColor(to_uint8(raw), cv2.COLOR_GRAY2BGR)

        seg_path = seg_dir / f"man_seg{i:03d}.tif"
        tra_path = tra_dir / f"man_track{i:03d}.tif"

        seg_mask = (tifffile.imread(str(seg_path)).astype(np.int32)
                    if seg_path.exists() else np.zeros((h, w), np.int32))
        tra_mask = (tifffile.imread(str(tra_path)).astype(np.int32)
                    if tra_path.exists() else np.zeros((h, w), np.int32))
        if seg_mask.ndim == 3: seg_mask = seg_mask[0]
        if tra_mask.ndim == 3: tra_mask = tra_mask[0]

        # fall back to TRA mask for boundaries when ST/SEG is absent
        if not seg_path.exists():
            seg_mask = tra_mask

        seg_to_tra = match_seg_to_tra(seg_mask, tra_mask)

        # parents whose daughters are born at frame i
        dividing = {p for (s, e, p) in tracks.values() if s == i and p != 0}

        for seg_id in np.unique(seg_mask):
            if seg_id == 0:
                continue
            tra_id = seg_to_tra.get(int(seg_id))
            color  = colors.get(tra_id, (200, 200, 200))
            label  = str(tra_id) if tra_id else "?"

            cell_bin = (seg_mask == seg_id).astype(np.uint8)
            contours, _ = cv2.findContours(cell_bin, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, color, CONTOUR_WIDTH)

            ys, xs = np.where(cell_bin)
            cy, cx = int(ys.mean()), int(xs.mean())

            if tra_id in dividing:
                cv2.circle(canvas, (cx, cy), 14, (0, 255, 255), 2)

            for dx, dy in ((-1, -1), (1, 1)):
                cv2.putText(canvas, label, (cx - 7 + dx, cy + 5 + dy),
                            cv2.FONT_HERSHEY_SIMPLEX, LABEL_SCALE,
                            (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(canvas, label, (cx - 7, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, LABEL_SCALE,
                        (255, 255, 255), 1, cv2.LINE_AA)

        _stamp_frame(canvas, i)
        writer.write(canvas)
        print(f"  [gt_video]  seq {seq}  frame {i+1:3d}/{n}", end="\r")

    writer.release()
    print(f"\n  -> {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Task 2 – Deep SORT tracker
# ══════════════════════════════════════════════════════════════════════════════

def run_deepsort(dataset_dir: Path, seq: str) -> list:
    """
    Build per-frame detections from ST/SEG masks, then run Deep SORT.

    Returns list of [frame_1based, track_id, x, y, w, h].
    Detections are cached in <dataset_dir>/<seq>_DET/detections.npy so that
    re-running the tracker does not repeat the (slow) feature extraction.
    Delete that file to force a rebuild.
    """
    seg_dir  = dataset_dir / f"{seq}_ST" / "SEG"
    img_dir  = dataset_dir / seq
    det_path = dataset_dir / f"{seq}_DET" / "detections.npy"

    # -- build or load cached detections --------------------------------------
    if not det_path.exists():
        det_path.parent.mkdir(parents=True, exist_ok=True)
        img_files = sorted(img_dir.glob("t*.tif"))
        rows = []
        n = len(img_files)
        for idx, img_path in enumerate(img_files):
            frame_no = idx + 1
            raw = tifffile.imread(str(img_path))
            if raw.ndim == 3:
                raw = raw[0]
            gray = to_uint8(raw)

            seg_path = seg_dir / f"man_seg{idx:03d}.tif"
            if not seg_path.exists():
                continue
            seg = tifffile.imread(str(seg_path)).astype(np.int32)
            if seg.ndim == 3:
                seg = seg[0]

            for cid in np.unique(seg):
                if cid == 0:
                    continue
                ys, xs = np.where(seg == cid)
                x, y = int(xs.min()), int(ys.min())
                w, h = int(xs.max()) - x + 1, int(ys.max()) - y + 1
                feat = patch_feature(gray, x, y, w, h)
                rows.append(np.concatenate(
                    [[frame_no, -1, x, y, w, h, 1., -1, -1, -1], feat]))
            print(f"  [deepsort]  building detections  {idx+1:3d}/{n}", end="\r")

        print()
        np.save(str(det_path), np.array(rows, dtype=np.float32))
        print(f"  [deepsort]  cached {len(rows)} detections -> {det_path}")

    det_mat = np.load(str(det_path))
    if det_mat.size == 0:
        print("  [deepsort]  WARNING: no detections found")
        return []

    min_f, max_f = int(det_mat[:, 0].min()), int(det_mat[:, 0].max())

    metric  = nn_matching.NearestNeighborDistanceMetric(
        "cosine", MAX_COSINE_DIST, NN_BUDGET)
    tracker = Tracker(metric)
    results = []
    n_frames = max_f - min_f + 1

    for frame_idx in range(min_f, max_f + 1):
        mask = det_mat[:, 0].astype(int) == frame_idx
        dets = [Detection(row[2:6], row[6], row[10:]) for row in det_mat[mask]]
        boxes  = np.array([d.tlwh for d in dets]) if dets else np.empty((0, 4))
        scores = np.array([d.confidence for d in dets]) if dets else np.empty((0,))
        keep   = preprocessing.non_max_suppression(boxes, NMS_MAX_OVERLAP, scores)
        dets   = [dets[i] for i in keep if dets[i].confidence >= MIN_CONFIDENCE]
        tracker.predict()
        tracker.update(dets)
        for track in tracker.tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue
            bbox = track.to_tlwh()
            results.append([frame_idx, track.track_id,
                             bbox[0], bbox[1], bbox[2], bbox[3]])
        print(f"  [deepsort]  tracking  frame {frame_idx - min_f + 1:3d}/{n_frames}",
              end="\r")

    print()
    return results   # 1-based frame indices


# ══════════════════════════════════════════════════════════════════════════════
# Task 3 – Build CTC RES directory
# ══════════════════════════════════════════════════════════════════════════════

def build_res_dir(dataset_dir: Path, seq: str, ds_results: list) -> Path:
    """
    Write <seq>_RES/mask*.tif + res_track.txt from Deep SORT results.

    Cell shapes are taken from ST/SEG masks (accurate boundaries).
    Each cell region is labelled with the Deep SORT track ID that has the
    highest bounding-box IoU with it.
    Tracks with temporal gaps are split into contiguous segments
    (new IDs are assigned) so that res_track.txt is always consistent.
    """
    seg_dir = dataset_dir / f"{seq}_ST" / "SEG"
    img_dir = dataset_dir / seq
    res_dir = dataset_dir / f"{seq}_RES"
    res_dir.mkdir(exist_ok=True)

    img_files   = sorted(img_dir.glob("t*.tif"))
    n_frames    = len(img_files)
    ds_by_frame = defaultdict(list)
    for row in ds_results:
        ds_by_frame[int(row[0]) - 1].append(row)   # 1-based -> 0-based

    # -- write mask*.tif -------------------------------------------------------
    ref_shape = None
    for idx in range(n_frames):
        seg_path = seg_dir / f"man_seg{idx:03d}.tif"
        if seg_path.exists():
            seg = tifffile.imread(str(seg_path)).astype(np.int32)
            if seg.ndim == 3:
                seg = seg[0]
            ref_shape = seg.shape
        else:
            if ref_shape is None:
                first = tifffile.imread(str(img_files[0]))
                ref_shape = (first.shape[-2], first.shape[-1])
            seg = np.zeros(ref_shape, dtype=np.int32)

        out    = np.zeros(seg.shape, dtype=np.uint16)
        tracks = ds_by_frame[idx]

        for seg_id in np.unique(seg):
            if seg_id == 0:
                continue
            ys, xs = np.where(seg == seg_id)
            sx, sy = int(xs.min()), int(ys.min())
            sw, sh = int(xs.max()) - sx + 1, int(ys.max()) - sy + 1

            best_tid, best_iou = None, 0.0
            for row in tracks:
                _, tid, rx, ry, rw, rh = row
                iou = bbox_iou((sx, sy, sw, sh),
                               (int(rx), int(ry), int(rw), int(rh)))
                if iou > best_iou:
                    best_iou, best_tid = iou, int(tid)

            if best_tid is not None and best_iou > 0.0:
                out[seg == seg_id] = best_tid

        tifffile.imwrite(str(res_dir / f"mask{idx:03d}.tif"), out)
        print(f"  [res]  writing masks  {idx+1:3d}/{n_frames}", end="\r")

    print()

    # -- derive res_track.txt from actual mask contents ------------------------
    # Scan what labels actually appear and on which frames
    track_frames: dict = defaultdict(list)
    for idx in range(n_frames):
        m = tifffile.imread(str(res_dir / f"mask{idx:03d}.tif")).astype(np.int32)
        for tid in np.unique(m):
            if tid != 0:
                track_frames[tid].append(idx)

    # Split tracks at temporal gaps; continuation runs get fresh unique IDs
    next_id     = (max(track_frames.keys(), default=0) + 1)
    segments    = []
    frame_remap: dict = defaultdict(dict)

    for tid in sorted(track_frames.keys()):
        frames = sorted(track_frames[tid])
        runs   = []
        rs, rp = frames[0], frames[0]
        for f in frames[1:]:
            if f == rp + 1:
                rp = f
            else:
                runs.append((rs, rp))
                rs = rp = f
        runs.append((rs, rp))

        segments.append((tid, runs[0][0], runs[0][1], 0))
        for rs, re in runs[1:]:
            nid = next_id;  next_id += 1
            segments.append((nid, rs, re, 0))
            for frame in range(rs, re + 1):
                frame_remap[frame][tid] = nid

    # Remap pixels in masks that received new IDs
    for frame, lmap in frame_remap.items():
        mp  = res_dir / f"mask{frame:03d}.tif"
        m   = tifffile.imread(str(mp)).astype(np.uint16)
        mn  = m.copy()
        for old, new in lmap.items():
            mn[m == old] = new
        tifffile.imwrite(str(mp), mn)

    with open(res_dir / "res_track.txt", "w") as f:
        for label, B, E, P in sorted(segments):
            f.write(f"{label} {B} {E} {P}\n")

    print(f"  [res]  {res_dir}  ({n_frames} masks, {len(segments)} segments)")
    return res_dir


# ══════════════════════════════════════════════════════════════════════════════
# Task 4 – DeepSORT result video
# ══════════════════════════════════════════════════════════════════════════════

def render_deepsort_video(dataset_dir: Path, seq: str,
                          res_dir: Path, out_path: Path):
    """
    Render coloured cell contours + IDs from the RES masks as an MP4 video.
    Each track ID gets a unique consistent colour.
    """
    img_dir   = dataset_dir / seq
    img_files = sorted(img_dir.glob("t*.tif"))
    n_frames  = len(img_files)

    # collect all track IDs for a consistent colour map
    all_ids: set = set()
    for idx in range(n_frames):
        mp = res_dir / f"mask{idx:03d}.tif"
        if mp.exists():
            m = tifffile.imread(str(mp)).astype(np.int32)
            all_ids.update(int(v) for v in np.unique(m) if v != 0)
    colors = cell_color_map(list(all_ids))

    first = tifffile.imread(str(img_files[0]))
    h, w  = first.shape[-2], first.shape[-1]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, FPS, (w, h))

    for idx, img_path in enumerate(img_files):
        raw = tifffile.imread(str(img_path))
        if raw.ndim == 3:
            raw = raw[0]
        canvas = cv2.cvtColor(to_uint8(raw), cv2.COLOR_GRAY2BGR)

        mp = res_dir / f"mask{idx:03d}.tif"
        res_mask = (tifffile.imread(str(mp)).astype(np.int32)
                    if mp.exists() else np.zeros((h, w), np.int32))
        if res_mask.ndim == 3:
            res_mask = res_mask[0]

        for tid in np.unique(res_mask):
            if tid == 0:
                continue
            color    = colors.get(int(tid), (200, 200, 200))
            cell_bin = (res_mask == tid).astype(np.uint8)
            contours, _ = cv2.findContours(cell_bin, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, color, CONTOUR_WIDTH)

            ys, xs = np.where(cell_bin)
            cy, cx = int(ys.mean()), int(xs.mean())
            label  = str(int(tid))
            for dx, dy in ((-1, -1), (1, 1)):
                cv2.putText(canvas, label, (cx - 7 + dx, cy + 5 + dy),
                            cv2.FONT_HERSHEY_SIMPLEX, LABEL_SCALE,
                            (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(canvas, label, (cx - 7, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, LABEL_SCALE,
                        (255, 255, 255), 1, cv2.LINE_AA)

        _stamp_frame(canvas, idx)
        writer.write(canvas)
        print(f"  [ds_video]  seq {seq}  frame {idx+1:3d}/{n_frames}", end="\r")

    writer.release()
    print(f"\n  -> {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Task 5 – CTC metric evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_ctc(dataset_dir: Path, seq: str, res_dir: Path) -> dict:
    """
    Evaluate tracking results with the official py-ctcmetrics library.

    Returns a dict with keys: DET, SEG, TRA, AOGM, AOGM_NS, AOGM_FN,
    AOGM_FP, AOGM_ED, AOGM_EA, AOGM_EC.
    Returns {} if py-ctcmetrics is not installed (install with
    'pip install py-ctcmetrics').
    """
    try:
        from ctc_metrics import evaluate_sequence
    except ImportError:
        print("  [eval]  py-ctcmetrics not installed — skipping.")
        print("          Install with:  pip install py-ctcmetrics")
        return {}

    gt_dir = str(dataset_dir / f"{seq}_GT")
    return evaluate_sequence(
        res=str(res_dir),
        gt=gt_dir,
        metrics=["DET", "SEG", "TRA"],
        threads=1,
    )
