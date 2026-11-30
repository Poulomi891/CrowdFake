#!/usr/bin/env python3
"""
50-50 Face Morph and Replacement for Multiple Images
YOLOv8-Face + InsightFace landmarks + Histogram Matching + Laplacian Pyramid Blending
Blends faces [--src1-index] and [--src2-index] 50-50, then replaces face [--dst-index] for all images in input directory.
Saves face coordinates and metadata in JSON alongside the output image.

Run with defaults:
  python3 5050.py
Or with explicit args:
  python3 5050.py --src1-index 0 --src2-index 1 --dst-index 2
"""

import os
import cv2
import numpy as np
import argparse
import json
from ultralytics import YOLO
import insightface
from skimage.exposure import match_histograms

# -----------------------------
# Paths (defaults)
# -----------------------------
MODEL_PATH = "/home/sharayu/Downloads/face_tracker.pt"
INPUT_DIR = "/home/sharayu/dataset preparation"
OUTPUT_DIR = "/home/sharayu/5050/5050/5050output"

# Supported image extensions
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# -----------------------------
# Utilities
# -----------------------------
def histogram_match_color(src, ref, mask=None):
    if src.size == 0 or ref.size == 0:
        return src
    matched = match_histograms(src, ref, channel_axis=-1).astype(np.uint8)
    if mask is not None:
        sel = mask > 0
        out = src.copy()
        for c in range(src.shape[2]):
            out[..., c][sel] = matched[..., c][sel]
        return out
    return matched

def simple_blend(src, dst, mask):
    if mask.ndim == 3:
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = mask
    mask_float = mask_gray.astype(np.float32) / 255.0
    mask_float = mask_float[..., np.newaxis]
    src_float = src.astype(np.float32)
    dst_float = dst.astype(np.float32)
    result = src_float * mask_float + dst_float * (1.0 - mask_float)
    return np.clip(result, 0, 255).astype(np.uint8)

def laplacian_blend(src, dst, mask, levels=4):
    min_size = 8
    if src.shape[0] < min_size or src.shape[1] < min_size:
        return simple_blend(src, dst, mask)

    if mask.ndim == 3:
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = mask
    mg = mask_gray.astype(np.float32) / 255.0
    mg = mg[..., np.newaxis]

    sizes = [(src.shape[1], src.shape[0])]
    for _ in range(levels):
        w, h = sizes[-1]
        w = max(8, (w // 2) * 2)
        h = max(8, (h // 2) * 2)
        sizes.append((w, h))
        if w <= 8 or h <= 8:
            levels = len(sizes) - 1
            break

    gp_src = [src.astype(np.float32)]
    gp_dst = [dst.astype(np.float32)]
    gp_mask = [mg.astype(np.float32)]

    for i in range(levels):
        target_size = sizes[i + 1]
        down_src = cv2.pyrDown(gp_src[-1], dstsize=target_size)
        down_dst = cv2.pyrDown(gp_dst[-1], dstsize=target_size)
        down_mask = cv2.pyrDown(gp_mask[-1], dstsize=target_size)
        gp_src.append(down_src)
        gp_dst.append(down_dst)
        gp_mask.append(down_mask)

    lp_src = []
    lp_dst = []
    for i in range(levels, 0, -1):
        target_size = sizes[i - 1]
        up_src = cv2.pyrUp(gp_src[i], dstsize=target_size)
        up_dst = cv2.pyrUp(gp_dst[i], dstsize=target_size)
        src_prev = cv2.resize(gp_src[i-1], target_size, interpolation=cv2.INTER_LINEAR)
        dst_prev = cv2.resize(gp_dst[i-1], target_size, interpolation=cv2.INTER_LINEAR)
        up_src = cv2.resize(up_src, target_size, interpolation=cv2.INTER_LINEAR)
        up_dst = cv2.resize(up_dst, target_size, interpolation=cv2.INTER_LINEAR)
        lp_src.append(src_prev - up_src)
        lp_dst.append(dst_prev - up_dst)

    blended_pyr = []
    gm_stack = gp_mask[::-1]
    for ls, ld, gm in zip(lp_src, lp_dst, gm_stack[1:]):
        gm_resized = cv2.resize(gm, (ls.shape[1], ls.shape[0]), interpolation=cv2.INTER_LINEAR)
        blended_pyr.append(ls * gm_resized + ld * (1.0 - gm_resized))

    final_mask = gp_mask[-1]
    if final_mask.ndim == 2:
        final_mask = final_mask[..., np.newaxis]

    result = gp_src[-1] * final_mask + gp_dst[-1] * (1.0 - final_mask)
    for i in range(len(blended_pyr)-1, -1, -1):
        target_size = sizes[i]
        result = cv2.pyrUp(result, dstsize=target_size)
        result += blended_pyr[i]

    return np.clip(result, 0, 255).astype(np.uint8)

def warp_face(src, src_pts, dst_pts, out_size):
    if src_pts.shape[0] < 4:
        M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
        if M is None:
            raise RuntimeError("Affine estimation failed.")
        warped = cv2.warpAffine(src, M, out_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    else:
        M = cv2.findHomography(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0)[0]
        if M is None:
            raise RuntimeError("Homography estimation failed.")
        warped = cv2.warpPerspective(src, M, out_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return warped

def extract_landmarks(face_obj):
    for attr in ("landmark_2d_106", "landmark_3d_68", "kps", "landmark"):
        lm = getattr(face_obj, attr, None)
        if lm is not None:
            arr = np.asarray(lm, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                return arr[:, :2]
    return None

# -----------------------------
# Process Single Image
# -----------------------------
def process_image(img_path, face_model, insight_app, args):
    print(f"[INFO] Processing image: {img_path}")
    img = cv2.imread(img_path)
    if img is None:
        return
    H, W = img.shape[:2]

    results = face_model(img, verbose=False)
    if len(results) == 0 or results[0].boxes is None:
        return
    xyxy = results[0].boxes.xyxy.cpu().numpy().astype(int)
    ids = results[0].boxes.id.cpu().numpy().astype(int) if hasattr(results[0].boxes, 'id') and results[0].boxes.id is not None else np.arange(len(xyxy))
    boxes_with_ids = sorted(zip(xyxy, ids), key=lambda x: x[0][0])
    boxes = [b[0] for b in boxes_with_ids]
    face_ids = [b[1] for b in boxes_with_ids]

    face_results = insight_app.get(img)
    if face_results is None or len(face_results) == 0:
        return
    face_results = sorted(face_results, key=lambda f: f.bbox[0])

    max_idx = max(args.src1_index, args.src2_index, args.dst_index)
    if max_idx >= len(face_results):
        return

    face_src1 = face_results[args.src1_index]
    face_src2 = face_results[args.src2_index]
    face_dst = face_results[args.dst_index]

    src1_lm = extract_landmarks(face_src1)
    src2_lm = extract_landmarks(face_src2)
    dst_lm = extract_landmarks(face_dst)
    if src1_lm is None or src2_lm is None or dst_lm is None:
        return

    n_lm = min(src1_lm.shape[0], src2_lm.shape[0], dst_lm.shape[0])
    src1_lm = src1_lm[:n_lm]
    src2_lm = src2_lm[:n_lm]
    dst_lm = dst_lm[:n_lm]

    alpha = 0.5
    avg_lm = alpha * src1_lm + (1 - alpha) * src2_lm

    padding = 20
    src1_crop = img[
        max(int(np.min(src1_lm[:, 1]) - padding), 0):min(int(np.max(src1_lm[:, 1]) + padding), H - 1),
        max(int(np.min(src1_lm[:, 0]) - padding), 0):min(int(np.max(src1_lm[:, 0]) + padding), W - 1)
    ].copy()
    src1_local = src1_lm.copy()
    src1_local[:, 0] -= np.min(src1_lm[:, 0]) - padding
    src1_local[:, 1] -= np.min(src1_lm[:, 1]) - padding

    src2_crop = img[
        max(int(np.min(src2_lm[:, 1]) - padding), 0):min(int(np.max(src2_lm[:, 1]) + padding), H - 1),
        max(int(np.min(src2_lm[:, 0]) - padding), 0):min(int(np.max(src2_lm[:, 0]) + padding), W - 1)
    ].copy()
    src2_local = src2_lm.copy()
    src2_local[:, 0] -= np.min(src2_lm[:, 0]) - padding
    src2_local[:, 1] -= np.min(src2_lm[:, 1]) - padding

    minx = max(int(np.min(avg_lm[:, 0]) - padding), 0)
    miny = max(int(np.min(avg_lm[:, 1]) - padding), 0)
    maxx = min(int(np.max(avg_lm[:, 0]) + padding), W - 1)
    maxy = min(int(np.max(avg_lm[:, 1]) + padding), H - 1)
    morph_size = (maxx - minx, maxy - miny)
    avg_local = avg_lm.copy()
    avg_local[:, 0] -= minx
    avg_local[:, 1] -= miny

    warped1 = warp_face(src1_crop, src1_local, avg_local, morph_size)
    warped2 = warp_face(src2_crop, src2_local, avg_local, morph_size)
    morphed = ((warped1.astype(np.float32) + warped2.astype(np.float32)) / 2).astype(np.uint8)

    hull_idx = cv2.convexHull(dst_lm, returnPoints=False)
    idx = hull_idx[:, 0]
    src_sub = avg_local[idx]
    dst_sub = dst_lm[idx]

    warped_full = warp_face(morphed, src_sub, dst_sub, (W, H))

    mask_full = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(mask_full, np.int32(dst_sub), 255)

    x, y, w_box, h_box = cv2.boundingRect(np.int32(dst_sub))
    dst_roi = img[y:y + h_box, x:x + w_box]
    warped_roi = warped_full[y:y + h_box, x:x + w_box]
    mask_roi = mask_full[y:y + h_box, x:x + w_box]

    if warped_roi.shape[:2] != dst_roi.shape[:2]:
        warped_roi = cv2.resize(warped_roi, (dst_roi.shape[1], dst_roi.shape[0]), interpolation=cv2.INTER_LINEAR)
        mask_roi = cv2.resize(mask_roi, (dst_roi.shape[1], dst_roi.shape[0]), interpolation=cv2.INTER_NEAREST)

    warped_roi = histogram_match_color(warped_roi, dst_roi, mask=mask_roi)
    mask_small = ((mask_roi > 127).astype(np.uint8) * 255)
    blended_roi = laplacian_blend(warped_roi, dst_roi, mask_small, levels=4)

    result = img.copy()
    result[y:y + h_box, x:x + w_box] = blended_roi

    # ---------------- Save Metadata ----------------
    metadata = {
        "image_path": img_path,
        "manipulation_type": "face_morph_and_replace",
        "source_face1_index": args.src1_index,
        "source_face2_index": args.src2_index,
        "destination_face_index": args.dst_index,
        "faces": []
    }

    for face_obj, box, face_id in zip(face_results, boxes, face_ids):
        lm = extract_landmarks(face_obj)
        lm_list = lm.tolist() if lm is not None else []
        metadata["faces"].append({
            "id": int(face_id),
            "bbox": [int(box[0]), int(box[1]), int(box[2]), int(box[3])],
            "landmarks": lm_list
        })

    base_name = os.path.splitext(os.path.basename(img_path))[0]
    out_path = os.path.join(args.output_dir, f"{base_name}_morphed_{args.src1_index}_{args.src2_index}_to_{args.dst_index}.jpg")
    cv2.imwrite(out_path, result)

    json_path = os.path.join(args.output_dir, f"{base_name}_morphed_{args.src1_index}_{args.src2_index}_to_{args.dst_index}.json")
    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=4)

# -----------------------------
# Main
# -----------------------------
def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    if not os.path.exists(args.yolo_weights):
        raise FileNotFoundError(f"YOLO weights not found: {args.yolo_weights}")
    face_model = YOLO(args.yolo_weights)

    insight_app = insightface.app.FaceAnalysis(name="buffalo_l")
    ctx_id = -1 if args.device == "cpu" else 0
    insight_app.prepare(ctx_id=ctx_id, det_size=(640, 640))

    image_paths = [
        os.path.join(args.input_dir, f) for f in os.listdir(args.input_dir)
        if os.path.isfile(os.path.join(args.input_dir, f)) and f.lower().endswith(IMAGE_EXTENSIONS)
    ]
    for img_path in image_paths:
        process_image(img_path, face_model, insight_app, args)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--yolo-weights", type=str, default=MODEL_PATH)
    p.add_argument("--input-dir", type=str, default=INPUT_DIR)
    p.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    p.add_argument("--src1-index", type=int, default=0)
    p.add_argument("--src2-index", type=int, default=1)
    p.add_argument("--dst-index", type=int, default=2)
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    args = p.parse_args()
    main(args)
