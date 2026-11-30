#!/usr/bin/env python3
import os
import cv2
import numpy as np
import argparse
import re
import json
from ultralytics import YOLO
import insightface
from skimage.exposure import match_histograms

# -----------------------------
# Paths
# -----------------------------
MODEL_PATH = "/home/sharayu/Downloads/face_tracker.pt"
SOURCE_DIR = "/home/sharayu/Downloads/archive(1)/Humans"
TARGET_DIR = "/home/sharayu/Real"
OUTPUT_DIR = "/home/sharayu/sharayu/Facesynthesis_output"

# -----------------------------
# Utilities
# -----------------------------
def extract_number(filename):
    """Extract numeric part from filename (e.g., 'source_face_1.jpg' -> 1, 'real2.jpg' -> 2, '1 (3276).JPG' -> 1)."""
    match = re.search(r'\d+', filename)
    return int(match.group()) if match else float('inf')

def histogram_match_color(src, ref, mask=None):
    """Match colors of src to ref. If mask is provided, apply matched pixels only where mask>0."""
    if src.size == 0 or ref.size == 0:
        print("[WARNING] Empty source or reference image in histogram matching.")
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
    """Simple alpha blending for small ROIs or when pyramid blending fails."""
    if mask.ndim == 3:
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = mask
    mask_float = mask_gray.astype(np.float32) / 255.0
    mask_float = mask_float[..., np.newaxis]  # Ensure (H,W,1)
    
    src_float = src.astype(np.float32)
    dst_float = dst.astype(np.float32)
    
    result = src_float * mask_float + dst_float * (1.0 - mask_float)
    return np.clip(result, 0, 255).astype(np.uint8)

def laplacian_blend(src, dst, mask, levels=4):
    """
    src, dst: HxWx3 np.uint8
    mask: HxW or HxWx1, uint8 where >0 is foreground
    returns blended HxWx3 uint8
    """
    min_size = 32
    orig_h, orig_w = src.shape[:2]
    if src.shape[0] < min_size or src.shape[1] < min_size:
        print(f"[WARNING] ROI too small ({src.shape[0]}x{src.shape[1]}). Using simple blend.")
        return simple_blend(src, dst, mask)

    # Ensure even dimensions
    h, w = src.shape[:2]
    pad_h = 0 if h % 2 == 0 else 1
    pad_w = 0 if w % 2 == 0 else 1
    if pad_h or pad_w:
        src = cv2.copyMakeBorder(src, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        dst = cv2.copyMakeBorder(dst, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)

    # Convert mask to single-channel float
    if mask.ndim == 3:
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = mask
    mg = mask_gray.astype(np.float32) / 255.0
    mg = mg[..., np.newaxis]  # Ensure (H,W,1)

    # Calculate feasible pyramid levels
    max_levels = min(
        int(np.log2(src.shape[0] / 8)),
        int(np.log2(src.shape[1] / 8)),
        levels
    )
    if max_levels < 1:
        print(f"[WARNING] ROI size ({src.shape[0]}x{src.shape[1]}) too small for pyramid blending. Using simple blend.")
        return simple_blend(src, dst, mask)

    # Build Gaussian pyramids
    sizes = [(src.shape[1], src.shape[0])]
    for i in range(max_levels):
        w, h = sizes[-1]
        w = max(8, (w + 1) // 2 * 2)  # Ensure even
        h = max(8, (h + 1) // 2 * 2)  # Ensure even
        sizes.append((w, h))

    gp_src = [src.astype(np.float32)]
    gp_dst = [dst.astype(np.float32)]
    gp_mask = [mg]

    try:
        for i in range(max_levels):
            target_size = sizes[i + 1]
            down_src = cv2.resize(gp_src[-1], target_size, interpolation=cv2.INTER_AREA)
            down_dst = cv2.resize(gp_dst[-1], target_size, interpolation=cv2.INTER_AREA)
            down_mask = cv2.resize(gp_mask[-1], target_size, interpolation=cv2.INTER_AREA)
            gp_src.append(down_src)
            gp_dst.append(down_dst)
            gp_mask.append(down_mask)
    except Exception as e:
        print(f"[WARNING] Pyramid creation failed at level {i+1}: {e}. Falling back to simple blend.")
        return simple_blend(src, dst, mask)

    # Build Laplacian pyramids
    lp_src = []
    lp_dst = []
    try:
        for i in range(max_levels, 0, -1):
            target_size = sizes[i - 1]
            up_src = cv2.resize(gp_src[i], target_size, interpolation=cv2.INTER_LINEAR)
            up_dst = cv2.resize(gp_dst[i], target_size, interpolation=cv2.INTER_LINEAR)
            src_prev = gp_src[i-1]
            dst_prev = gp_dst[i-1]
            lp_src.append(src_prev - up_src)
            lp_dst.append(dst_prev - up_dst)
    except Exception as e:
        print(f"[ERROR] Laplacian pyramid construction failed: {e}. Using simple blend.")
        return simple_blend(src, dst, mask)

    # Blend pyramids
    blended_pyr = []
    gm_stack = gp_mask[::-1]
    try:
        for ls, ld, gm in zip(lp_src, lp_dst, gm_stack[1:]):
            gm_resized = cv2.resize(gm, (ls.shape[1], ls.shape[0]), interpolation=cv2.INTER_LINEAR)
            gm_resized = gm_resized[..., np.newaxis]  # Ensure (H,W,1)
            blended_pyr.append(ls * gm_resized + ld * (1.0 - gm_resized))
    except Exception as e:
        print(f"[ERROR] Pyramid blending failed: {e}. Using simple blend.")
        return simple_blend(src, dst, mask)

    # Reconstruct
    final_mask = gm_stack[0]
    final_mask = cv2.resize(final_mask, (gp_src[-1].shape[1], gp_src[-1].shape[0]), interpolation=cv2.INTER_LINEAR)
    final_mask = final_mask[..., np.newaxis]  # Ensure (H,W,1)

    try:
        result = gp_src[-1] * final_mask + gp_dst[-1] * (1.0 - final_mask)
        for i in range(len(blended_pyr)-1, -1, -1):
            target_size = sizes[i]
            result = cv2.resize(result, target_size, interpolation=cv2.INTER_LINEAR)
            result = result + blended_pyr[i]
    except Exception as e:
        print(f"[ERROR] Pyramid reconstruction failed: {e}. Using simple blend.")
        return simple_blend(src, dst, mask)

    # Crop to original size
    result = result[:orig_h, :orig_w]
    result = np.clip(result, 0, 255).astype(np.uint8)
    return result

def warp_face(src_face, src_pts, dst_pts, out_size):
    """Warp src_face so src_pts -> dst_pts using homography."""
    try:
        if src_pts.shape[0] < 4:
            M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
            if M is None:
                raise RuntimeError("Affine estimation failed.")
            warped = cv2.warpAffine(src_face, M, out_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        else:
            M = cv2.findHomography(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0)[0]
            if M is None:
                raise RuntimeError("Homography estimation failed.")
            warped = cv2.warpPerspective(src_face, M, out_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return warped
    except Exception as e:
        print(f"[ERROR] Warping failed: {e}")
        raise

# -----------------------------
# JSON Metadata
# -----------------------------
def save_json_metadata_fixed(out_path, source_file, target_file, src_index, dst_index,
                             tampered_bbox, all_target_bboxes):
    """
    Save complete metadata:
    - tampered_face_bbox: [x, y, w, h] of the manipulated face
    - all_target_face_bboxes: list of all YOLO-detected faces in target
    """
    json_path = os.path.splitext(out_path)[0] + ".json"
    metadata = {
        "source_file": source_file,
        "target_file": target_file,
        "src_index": src_index,
        "dst_index": dst_index,
        "tampered_face_bbox": tampered_bbox,                    # Exact blended region
        "all_target_face_bboxes": all_target_bboxes,            # All faces in target
        "output_image": os.path.basename(out_path)
    }
    try:
        with open(json_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        print(f"[INFO] Saved metadata to: {json_path}")
    except Exception as e:
        print(f"[ERROR] Failed to save JSON metadata to {json_path}: {e}")

# -----------------------------
# Main
# -----------------------------
def main(args):
    try:
        os.makedirs(args.output_dir, exist_ok=True)

        # Load models
        try:
            if not os.path.exists(args.yolo_weights):
                raise FileNotFoundError(f"YOLO weights not found: {args.yolo_weights}")
            face_model = YOLO(args.yolo_weights)
        except Exception as e:
            print(f"[ERROR] Failed to load YOLO model: {e}")
            return

        try:
            insight_app = insightface.app.FaceAnalysis(name="buffalo_l")
            ctx_id = -1 if args.device == "cpu" else 0
            insight_app.prepare(ctx_id=ctx_id, det_size=(640, 640), det_thresh=0.3)
        except Exception as e:
            print(f"[ERROR] Failed to initialize InsightFace: {e}")
            return

        # Get list of source images
        try:
            source_files = sorted(
                [f for f in os.listdir(args.source_dir) if f.lower().endswith(('.jpg', '.jpeg'))],
                key=lambda x: extract_number(x) if extract_number(x) is not None else float('inf')
            )
            if not source_files:
                print(f"[ERROR] No .jpg/.jpeg files found in source directory: {args.source_dir}")
                return
        except Exception as e:
            print(f"[ERROR] Failed to list source files: {e}")
            return

        # Get list of target images (real1.jpg to real3780.jpg)
        try:
            target_files = sorted(
                [f for f in os.listdir(args.target_dir) if f.lower().endswith(('.jpg', '.jpeg')) and f in [
                    f'real{i}.jpg' for i in range(1, 3781)
                ]],
                key=lambda x: extract_number(x) if extract_number(x) is not None else float('inf')
            )
            if not target_files:
                print(f"[ERROR] No matching .jpg/.jpeg files found in target directory: {args.target_dir}")
                return
            if len(target_files) != 3780:
                print(f"[WARNING] Expected 3780 target images, found {len(target_files)} in {args.target_dir}")
        except Exception as e:
            print(f"[ERROR] Failed to list target files: {e}")
            return

        # Initialize counter for processed images
        processed_count = 0

        # Pair source and target images
        num_pairs = min(len(source_files), len(target_files))
        print(f"[INFO] Processing {num_pairs} source-target pairs")

        def extract_landmarks(face_obj):
            for attr in ("landmark", "landmark_2d_106", "landmark_3d_68", "kps"):
                lm = getattr(face_obj, attr, None)
                if lm is not None:
                    arr = np.asarray(lm, dtype=np.float32)
                    if arr.ndim == 2 and arr.shape[1] >= 2:
                        return arr[:, :2]
            return None

        for i in range(num_pairs):
            source_file = source_files[i % len(source_files)]  # Loop source files if fewer than targets
            target_file = target_files[i]
            source_image_path = os.path.join(args.source_dir, source_file)
            target_image_path = os.path.join(args.target_dir, target_file)
            target_num = extract_number(target_file)
            out_path = os.path.join(args.output_dir, f"fake_deidentification{target_num}.jpg")

            print(f"[INFO] Processing pair {i+1}/{num_pairs}: source {source_file} to target {target_file}")

            try:
                # Load source image
                source_img = cv2.imread(source_image_path)
                if source_img is None:
                    print(f"[ERROR] Failed to read source image: {source_image_path}")
                    continue
                source_H, source_W = source_img.shape[:2]

                # Detect faces with YOLO for source
                results_src = face_model(source_img, verbose=False)
                if len(results_src) == 0:
                    print(f"[ERROR] YOLO returned no results for source {source_file}")
                    continue
                r0_src = results_src[0]
                if getattr(r0_src, "boxes", None) is None or getattr(r0_src.boxes, "xyxy", None) is None:
                    print(f"[ERROR] YOLO returned no boxes for source {source_file}")
                    continue
                xyxy_src = r0_src.boxes.xyxy.cpu().numpy().astype(int)
                boxes_src = sorted([tuple(b) for b in xyxy_src], key=lambda b: b[0])
                if len(boxes_src) <= args.src_index:
                    print(f"[ERROR] Not enough faces in source image {source_file}. Found {len(boxes_src)}")
                    continue

                # Get landmarks via InsightFace for source
                face_results_src = insight_app.get(source_img)
                if face_results_src is None or len(face_results_src) == 0:
                    print(f"[ERROR] InsightFace returned no faces/landmarks for source {source_file}. Check image quality or adjust det_thresh.")
                    continue
                face_results_src = sorted(face_results_src, key=lambda f: f.bbox[0])
                if len(face_results_src) <= args.src_index:
                    print(f"[ERROR] Not enough detected faces by InsightFace in source {source_file}. Found {len(face_results_src)}")
                    continue

                face_src = face_results_src[args.src_index]
                src_lm = extract_landmarks(face_src)
                if src_lm is None:
                    print(f"[ERROR] Could not extract usable landmarks for source {source_file}. Possible issues: low face confidence or missing landmarks.")
                    continue

                # Compute source crop bounding box
                sx1 = max(int(np.min(src_lm[:, 0]) - 20), 0)
                sy1 = max(int(np.min(src_lm[:, 1]) - 20), 0)
                sx2 = min(int(np.max(src_lm[:, 0]) + 20), source_W - 1)
                sy2 = min(int(np.max(src_lm[:, 1]) + 20), source_H - 1)
                if sx2 <= sx1 or sy2 <= sy1:
                    print(f"[ERROR] Invalid source crop box for {source_file}: ({sx1},{sy1}) to ({sx2},{sy2})")
                    continue
                src_crop = source_img[sy1:sy2, sx1:sx2].copy()

                src_pts = src_lm.copy()
                src_pts[:, 0] -= sx1
                src_pts[:, 1] -= sy1

                # Load target image
                target_img = cv2.imread(target_image_path)
                if target_img is None:
                    print(f"[ERROR] Failed to read target image: {target_image_path}")
                    continue
                target_H, target_W = target_img.shape[:2]

                # Detect faces with YOLO for target
                results_dst = face_model(target_img, verbose=False)
                if len(results_dst) == 0:
                    print(f"[ERROR] YOLO returned no results for target {target_file}")
                    continue
                r0_dst = results_dst[0]
                if getattr(r0_dst, "boxes", None) is None or getattr(r0_dst.boxes, "xyxy", None) is None:
                    print(f"[ERROR] YOLO returned no boxes for target {target_file}")
                    continue
                xyxy_dst = r0_dst.boxes.xyxy.cpu().numpy().astype(int)
                boxes_dst = sorted([tuple(b) for b in xyxy_dst], key=lambda b: b[0])
                if len(boxes_dst) <= args.dst_index:
                    print(f"[ERROR] Not enough faces in target image {target_file}. Found {len(boxes_dst)}")
                    continue

                # Get landmarks via InsightFace for target
                face_results_dst = insight_app.get(target_img)
                if face_results_dst is None or len(face_results_dst) == 0:
                    print(f"[ERROR] InsightFace returned no faces/landmarks for target {target_file}. Check image quality or adjust det_thresh.")
                    continue
                face_results_dst = sorted(face_results_dst, key=lambda f: f.bbox[0])
                if len(face_results_dst) <= args.dst_index:
                    print(f"[ERROR] Not enough detected faces by InsightFace in target {target_file}. Found {len(face_results_dst)}")
                    continue

                face_dst = face_results_dst[args.dst_index]
                dst_lm = extract_landmarks(face_dst)
                if dst_lm is None:
                    print(f"[ERROR] Could not extract usable landmarks for target {target_file}. Possible issues: low face confidence or missing landmarks.")
                    continue

                dst_pts = dst_lm.copy()

                # Select landmark points for warping
                hull_idx = cv2.convexHull(dst_pts, returnPoints=False)
                idx = hull_idx[:, 0]
                n_src = src_pts.shape[0]
                n_dst = dst_pts.shape[0]
                if n_src == n_dst:
                    src_sub = src_pts[idx]
                    dst_sub = dst_pts[idx]
                else:
                    n = min(n_src, n_dst)
                    src_idx = np.linspace(0, n_src - 1, n).astype(int)
                    dst_idx = np.linspace(0, n_dst - 1, n).astype(int)
                    src_sub = src_pts[src_idx]
                    dst_sub = dst_pts[dst_idx]

                # Warp source face to target
                out_size_full = (target_W, target_H)
                try:
                    warped_full = warp_face(src_crop, src_sub, dst_sub, out_size_full)
                except Exception as e:
                    print(f"[ERROR] Warping failed for pair {source_file} to {target_file}: {e}")
                    continue

                # Build mask for destination face
                mask_full = np.zeros((target_H, target_W), dtype=np.uint8)
                cv2.fillConvexPoly(mask_full, np.int32(dst_sub), 255)

                # Extract ROIs
                x, y, w_box, h_box = cv2.boundingRect(np.int32(dst_sub))
                if w_box <= 0 or h_box <= 0:
                    print(f"[ERROR] Invalid destination bounding box for {target_file}: {w_box}x{h_box}")
                    continue

                dst_roi = target_img[y:y+h_box, x:x+w_box]
                warped_roi = warped_full[y:y+h_box, x:x+w_box]
                mask_roi = mask_full[y:y+h_box, x:x+w_box]

                if warped_roi.shape[:2] != dst_roi.shape[:2]:
                    warped_roi = cv2.resize(warped_roi, (dst_roi.shape[1], dst_roi.shape[0]), interpolation=cv2.INTER_LINEAR)
                    mask_roi = cv2.resize(mask_roi, (dst_roi.shape[1], dst_roi.shape[0]), interpolation=cv2.INTER_NEAREST)

                # Histogram match inside ROI
                warped_roi = histogram_match_color(warped_roi, dst_roi, mask=mask_roi)

                # Convert mask to single-channel uint8
                if mask_roi.ndim == 3:
                    mask_small = cv2.cvtColor(mask_roi, cv2.COLOR_BGR2GRAY)
                else:
                    mask_small = mask_roi
                mask_small = (mask_small > 127).astype(np.uint8) * 255

                print(f"[DEBUG] ROI size for pair {source_file} to {target_file}: {dst_roi.shape[0]}x{dst_roi.shape[1]}")

                # Blend
                blended_roi = laplacian_blend(warped_roi, dst_roi, mask_small, levels=4)

                # Ensure blended_roi matches dst_roi size
                if blended_roi.shape[:2] != dst_roi.shape[:2]:
                    blended_roi = cv2.resize(blended_roi, (dst_roi.shape[1], dst_roi.shape[0]), interpolation=cv2.INTER_LINEAR)

                # Compose final image
                result = target_img.copy()
                result[y:y+h_box, x:x+w_box] = blended_roi

                # Save output image
                try:
                    cv2.imwrite(out_path, result)
                    print(f"[INFO] Saved replicated face image: {out_path}")
                    processed_count += 1
                except Exception as e:
                    print(f"[ERROR] Failed to save image {out_path}: {e}")
                    continue

                # === NEW: Collect ALL target face bboxes (YOLO) ===
                all_target_bboxes = []
                for box in boxes_dst:
                    x1, y1, x2, y2 = map(int, box)
                    all_target_bboxes.append([x1, y1, x2 - x1, y2 - y1])  # [x, y, w, h]

                # === Tampered (blended) face bbox ===
                tampered_bbox = [int(x), int(y), int(w_box), int(h_box)]

                # === Save enhanced JSON ===
                save_json_metadata_fixed(
                    out_path,
                    source_file,
                    target_file,
                    args.src_index,
                    args.dst_index,
                    tampered_bbox,
                    all_target_bboxes
                )

            except Exception as e:
                print(f"[ERROR] Failed processing pair {source_file} to {target_file}: {e}")
                continue

        # Print summary
        print(f"[SUMMARY] Processed {processed_count} out of {len(target_files)} target images.")
        if processed_count == 3780:
            print("[SUCCESS] All 3780 target images were successfully processed.")
        else:
            print(f"[WARNING] Only {processed_count} out of 3780 target images were processed successfully.")

    except Exception as e:
        print(f"[ERROR] Unexpected error in main: {e}")

if __name__ == "__main__":
    try:
        p = argparse.ArgumentParser()
        p.add_argument("--yolo-weights", type=str, default=MODEL_PATH,
                       help="Path to YOLOv8-face weights (.pt)")
        p.add_argument("--source-dir", type=str, default=SOURCE_DIR,
                       help="Directory containing source images like source_face_1.jpg")
        p.add_argument("--target-dir", type=str, default=TARGET_DIR,
                       help="Directory containing target images like real1.jpg")
        p.add_argument("--output-dir", type=str, default=OUTPUT_DIR,
                       help="Directory to save results")
        p.add_argument("--src-index", type=int, default=0,
                       help="Index of source face (default=0)")
        p.add_argument("--dst-index", type=int, default=0,
                       help="Index of destination face (default=0)")
        p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"],
                       help="Device for InsightFace: 'cpu' or 'cuda'")
        args = p.parse_args()
        main(args)
    except Exception as e:
        print(f"[ERROR] Failed to parse arguments or run main: {e}")
        exit(1)
