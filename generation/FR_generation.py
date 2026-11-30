import os
import cv2
import numpy as np
import argparse
import json
from ultralytics import YOLO
import insightface
from skimage.exposure import match_histograms

# -----------------------------
# Paths
# -----------------------------

MODEL_PATH = "/home/sharayu/Downloads/face_tracker.pt"
INPUT_DIR = "/home/sharayu/Real"
OUTPUT_DIR = "/home/sharayu/rep_json_output"

# Supported image extensions
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

# -----------------------------
# Utilities
# -----------------------------
def bbox_iou(a, b):
    """
    Compute IoU between two bboxes [x1, y1, x2, y2].
    """
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0 else 0.0

def find_best_match(insight_bbox, yolo_boxes, yolo_ids, iou_threshold=0.3):
    """
    Find best matching YOLO box/track ID for InsightFace bbox via max IoU.
    Returns (track_id, pos_in_sorted_list) or (None, None) if below threshold.
    """
    best_iou = 0.0
    best_id = None
    best_pos = None
    insight_bbox = np.array(insight_bbox)
    for pos, (ybox, yid) in enumerate(zip(yolo_boxes, yolo_ids)):
        iou = bbox_iou(insight_bbox, ybox)
        if iou > best_iou:
            best_iou = iou
            best_id = yid
            best_pos = pos
    if best_iou >= iou_threshold:
        return best_id, best_pos
    return None, None

def histogram_match_color(src, ref, mask=None):
    """
    Match colors of src to ref. If mask is provided (single-channel uint8), apply
    matched pixels only where mask>0; otherwise match whole image.
    """
    if src.size == 0 or ref.size == 0:
        return src
    matched = match_histograms(src, ref, channel_axis=-1).astype(np.uint8)
    if mask is not None:
        # ensure boolean mask
        sel = mask > 0
        out = src.copy()
        # apply per-channel
        for c in range(src.shape[2]):
            out[..., c][sel] = matched[..., c][sel]
        return out
    return matched

def simple_blend(src, dst, mask):
    """
    Simple alpha blending for small ROIs or when pyramid blending fails.
    src, dst: HxWx3 np.uint8
    mask: HxW or HxWx1, uint8 where >0 is foreground
    returns blended HxWx3 uint8
    """
    # Normalize mask to [0,1]
    if mask.ndim == 3:
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = mask
    mask_float = mask_gray.astype(np.float32) / 255.0
    mask_float = mask_float[..., np.newaxis]
    
    # Ensure src and dst are float for blending
    src_float = src.astype(np.float32)
    dst_float = dst.astype(np.float32)
    
    # Blend: result = src * mask + dst * (1 - mask)
    result = src_float * mask_float + dst_float * (1.0 - mask_float)
    return np.clip(result, 0, 255).astype(np.uint8)

def laplacian_blend(src, dst, mask, levels=2):
    """
    src, dst: HxWx3 np.uint8
    mask: HxW or HxWx1, uint8 where >0 is foreground
    returns blended HxWx3 uint8
    """
    # Validate input size
    min_size = 16  # Minimum size to allow pyramid operations
    if src.shape[0] < min_size or src.shape[1] < min_size:
        print(f"[WARNING] ROI too small ({src.shape[0]}x{src.shape[1]}). Using simple blend.")
        return simple_blend(src, dst, mask)

    # Normalize mask to float in [0,1], single channel
    if mask.ndim == 3:
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = mask
    if mask_gray.dtype != np.float32:
        mg = mask_gray.astype(np.float32) / 255.0
    else:
        mg = mask_gray
    mg = mg[..., np.newaxis]

    # Compute sizes for each pyramid level, ensuring valid dimensions
    sizes = [(src.shape[1], src.shape[0])]  # (width, height)
    for _ in range(levels):
        w, h = sizes[-1]
        # Compute half size, rounded down, ensure even and minimum 16
        w = max(16, (w // 2) * 2)
        h = max(16, (h // 2) * 2)
        sizes.append((w, h))
        if w <= 16 or h <= 16:
            levels = len(sizes) - 1
            break

    print(f"[DEBUG] Pyramid sizes: {sizes}")

    gp_src = [src.astype(np.float32)]
    gp_dst = [dst.astype(np.float32)]
    gp_mask = [mg.astype(np.float32)]

    # Build Gaussian pyramids
    for i in range(levels):
        target_size = sizes[i + 1]
        print(f"[DEBUG] Building pyramid level {i+1}, target_size={target_size}")
        try:
            down_src = cv2.pyrDown(gp_src[-1], dstsize=target_size)
            down_dst = cv2.pyrDown(gp_dst[-1], dstsize=target_size)
            down_mask = cv2.pyrDown(gp_mask[-1], dstsize=target_size)
            # Verify sizes
            print(f"[DEBUG] down_src shape: {down_src.shape}, down_dst shape: {down_dst.shape}, down_mask shape: {down_mask.shape}")
            if down_src.shape[:2] != target_size:
                down_src = cv2.resize(down_src, target_size, interpolation=cv2.INTER_LINEAR)
            if down_dst.shape[:2] != target_size:
                down_dst = cv2.resize(down_dst, target_size, interpolation=cv2.INTER_LINEAR)
            if down_mask.shape[:2] != target_size:
                down_mask = cv2.resize(down_mask, target_size, interpolation=cv2.INTER_LINEAR)
            gp_src.append(down_src)
            gp_dst.append(down_dst)
            gp_mask.append(down_mask)
        except cv2.error as e:
            print(f"[WARNING] pyrDown failed at level {i+1}. Reducing levels to {i}.")
            levels = i
            sizes = sizes[:i+1]
            break

    # If no pyramid levels were created, use simple blend
    if levels == 0:
        print("[WARNING] No pyramid levels created. Using simple blend.")
        return simple_blend(src, dst, mask)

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
    for ls, ld, gm in zip(lp_src, lp_dst, gm_stack):
        gm_resized = cv2.resize(gm, (ls.shape[1], ls.shape[0]), interpolation=cv2.INTER_LINEAR)
        blended_pyr.append(ls * gm_resized[:,:,np.newaxis] + ld * (1.0 - gm_resized[:,:,np.newaxis]))

    # Ensure mask has correct shape for final blending
    final_mask = gp_mask[-1]
    if final_mask.ndim > 3:
        final_mask = final_mask.squeeze()
    if final_mask.ndim == 2:
        final_mask = final_mask[..., np.newaxis]
    print(f"[DEBUG] Final mask shape: {final_mask.shape}, gp_src[-1] shape: {gp_src[-1].shape}")

    result = gp_src[-1] * final_mask + gp_dst[-1] * (1.0 - final_mask)
    for i in range(len(blended_pyr)-1, -1, -1):
        target_size = sizes[i]
        result = cv2.pyrUp(result, dstsize=target_size)
        if result.shape[:2] != target_size:
            result = cv2.resize(result, target_size, interpolation=cv2.INTER_LINEAR)
        result = result + blended_pyr[i]

    result = np.clip(result, 0, 255).astype(np.uint8)
    return result

def warp_face(src_face, src_pts, dst_pts, out_size):
    """
    Warp src_face (HxWx3) so src_pts -> dst_pts using homography.
    src_pts and dst_pts are Nx2 float32 in image coordinates relative to src_face and output respectively.
    out_size: (width, height)
    """
    if src_pts.shape[0] < 4:
        # if less than 4 points, use estimateAffinePartial2D (affine)
        M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
        if M is None:
            raise RuntimeError("Affine/homography estimation failed.")
        warped = cv2.warpAffine(src_face, M, out_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    else:
        M, _ = cv2.findHomography(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None:
            raise RuntimeError("Homography estimation failed.")
        warped = cv2.warpPerspective(src_face, M, out_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return warped

# -----------------------------
# Processing function for a single image
# -----------------------------
def process_image(image_path, face_model, insight_app, args):
    print(f"[INFO] Processing image: {image_path}")
    
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Failed to read image: {image_path}")
        return

    H, W = img.shape[:2]

    # Check minimum image size
    if H < 100 or W < 100:
        print(f"[WARNING] Image too small ({W}x{H}) in {image_path}. Skipping.")
        return

    # Detect faces with YOLO
    results = face_model(img, verbose=False)
    if len(results) == 0:
        print(f"[ERROR] YOLO returned no results for {image_path}")
        return
    r0 = results[0]
    if getattr(r0, "boxes", None) is None or getattr(r0.boxes, "xyxy", None) is None:
        print(f"[ERROR] YOLO returned no boxes for {image_path}")
        return
    xyxy = r0.boxes.xyxy.cpu().numpy().astype(int)
    # Get face IDs if available
    ids = r0.boxes.id.cpu().numpy().astype(int) if hasattr(r0.boxes, 'id') and r0.boxes.id is not None else np.arange(len(xyxy))
    # Sort left->right
    boxes_with_ids = sorted(zip(xyxy, ids), key=lambda x: x[0][0])
    boxes = [np.array(b[0]) for b in boxes_with_ids]  # Ensure np.array for iou
    face_ids = [b[1] for b in boxes_with_ids]

    if len(boxes) < 2:
        print(f"[ERROR] Need at least 2 faces for replication in {image_path}. Found {len(boxes)}.")
        return

    # Get landmarks via InsightFace (works on full image)
    face_results_unsorted = insight_app.get(img)
    if face_results_unsorted is None or len(face_results_unsorted) == 0:
        print(f"[ERROR] InsightFace returned no faces/landmarks for {image_path}.")
        return
    
    # Sort InsightFace results left-to-right by bbox[0] for consistent positional indices
    face_results = sorted(face_results_unsorted, key=lambda f: f.bbox[0])
    if max(args.src_index, args.dst_index) >= len(face_results):
        print(f"[ERROR] Not enough detected faces by InsightFace in {image_path}. Found {len(face_results)}.")
        return

    # source & destination face objects (InsightFace face object, now positional)
    face_src = face_results[args.src_index]
    face_dst = face_results[args.dst_index]

    # Match src/dst to YOLO for track IDs and positions
    src_yolo_id, src_yolo_pos = find_best_match(face_src.bbox, boxes, face_ids)
    dst_yolo_id, dst_yolo_pos = find_best_match(face_dst.bbox, boxes, face_ids)
    if src_yolo_id is None or dst_yolo_id is None:
        print(f"[WARNING] Poor match (IoU<0.3) for src/dst InsightFace to YOLO in {image_path}. Check detections.")
    else:
        print(f"[INFO] Matched src YOLO ID {src_yolo_id} (pos {src_yolo_pos}), dst YOLO ID {dst_yolo_id} (pos {dst_yolo_pos})")

    # try multiple landmark names (robust)
    def extract_landmarks(face_obj):
        for attr in ("landmark", "landmark_2d_106", "landmark_3d_68", "kps"):
            lm = getattr(face_obj, attr, None)
            if lm is not None:
                arr = np.asarray(lm, dtype=np.float32)
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    return arr[:, :2]
        return None

    src_lm = extract_landmarks(face_src)
    dst_lm = extract_landmarks(face_dst)

    if src_lm is None or dst_lm is None:
        print(f"[ERROR] Could not extract usable landmarks for src/dst in {image_path}.")
        return

    # For warping we will work with: crop source face, compute src points relative to crop,
    # compute destination points in full image coords, warp the cropped source to destination canvas.
    # Compute source crop bounding box (tight around landmarks)
    sx1 = max(int(np.min(src_lm[:, 0]) - 20), 0)
    sy1 = max(int(np.min(src_lm[:, 1]) - 20), 0)
    sx2 = min(int(np.max(src_lm[:, 0]) + 20), W - 1)
    sy2 = min(int(np.max(src_lm[:, 1]) + 20), H - 1)
    if sx2 <= sx1 or sy2 <= sy1:
        print(f"[ERROR] Invalid source crop box in {image_path}: ({sx1},{sy1}) to ({sx2},{sy2})")
        return
    src_crop = img[sy1:sy2, sx1:sx2].copy()

    # adjust src landmarks to crop-local coordinates
    src_pts = src_lm.copy()
    src_pts[:, 0] -= sx1
    src_pts[:, 1] -= sy1

    # destination landmarks remain in full image coords
    dst_pts = dst_lm.copy()

    # for robust correspondence pick convex hull of destination landmarks (indices)
    hull_idx = cv2.convexHull(dst_pts, returnPoints=False)
    idx = hull_idx[:, 0]
    # But ensure idx indices are valid for src as well: when landmark counts differ, sample evenly
    n_src = src_pts.shape[0]
    n_dst = dst_pts.shape[0]
    if n_src == n_dst:
        src_sub = src_pts[idx]
        dst_sub = dst_pts[idx]
    else:
        # pick min(n_src, n_dst) evenly
        n = min(n_src, n_dst)
        src_idx = np.linspace(0, n_src - 1, n).astype(int)
        dst_idx = np.linspace(0, n_dst - 1, n).astype(int)
        src_sub = src_pts[src_idx]
        dst_sub = dst_pts[dst_idx]

    # Create destination canvas size = bounding rect of dst_sub (we will blend in this ROI)
    x, y, w_box, h_box = cv2.boundingRect(np.int32(dst_sub))
    # Add padding to ensure minimum size
    padding = 20
    x = max(x - padding, 0)
    y = max(y - padding, 0)
    w_box = min(w_box + 2 * padding, W - x)
    h_box = min(h_box + 2 * padding, H - y)
    # Ensure minimum size
    min_size = 32
    w_box = max(w_box, min_size)
    h_box = max(h_box, min_size)

    # Check if ROI is too small
    if w_box < 16 or h_box < 16:
        print(f"[WARNING] ROI too small ({w_box}x{h_box}) in {image_path}. Skipping.")
        return

    # Output size for warping (use full image size to keep mapping simple, then crop ROI)
    out_size_full = (W, H)
    try:
        warped_full = warp_face(src_crop, src_sub, dst_sub, out_size_full)
    except Exception as e:
        print(f"[ERROR] Warping failed in {image_path}: {e}")
        return

    # Build mask for destination face (full image)
    mask_full = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(mask_full, np.int32(dst_sub), 255)

    # Extract ROIs
    dst_roi = img[y:y+h_box, x:x+w_box]
    warped_roi = warped_full[y:y+h_box, x:x+w_box]
    mask_roi = mask_full[y:y+h_box, x:x+w_box]

    # Ensure ROI sizes match; resize warped and mask to match dst_roi if necessary
    if warped_roi.shape[:2] != dst_roi.shape[:2]:
        warped_roi = cv2.resize(warped_roi, (dst_roi.shape[1], dst_roi.shape[0]), interpolation=cv2.INTER_LINEAR)
        mask_roi = cv2.resize(mask_roi, (dst_roi.shape[1], dst_roi.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Histogram match inside ROI
    warped_roi = histogram_match_color(warped_roi, dst_roi, mask=mask_roi)

    # Convert mask to single-channel uint8 (0/255)
    if mask_roi.ndim == 3:
        mask_small = cv2.cvtColor(mask_roi, cv2.COLOR_BGR2GRAY)
    else:
        mask_small = mask_roi
    mask_small = (mask_small > 127).astype(np.uint8) * 255

    # Debug: Print ROI size before blending
    print(f"[DEBUG] ROI size for {image_path}: {dst_roi.shape[0]}x{dst_roi.shape[1]}")

    # Blend inside ROI
    blended_roi = laplacian_blend(warped_roi, dst_roi, mask_small, levels=2)

    # Compose final image
    result = img.copy()
    result[y:y+h_box, x:x+w_box] = blended_roi

    # Prepare metadata with enhanced info
    metadata = {
        "image_path": image_path,
        "manipulation_type": "face_replication",
        "source_face_index": args.src_index,  # Positional index in sorted InsightFace (left-to-right)
        "destination_face_index": args.dst_index,
        "source_bbox": face_src.bbox.tolist(),  # InsightFace src bbox
        "destination_bbox": face_dst.bbox.tolist(),  # InsightFace dst bbox
        "source_yolo_track_id": int(src_yolo_id) if src_yolo_id is not None else None,
        "destination_yolo_track_id": int(dst_yolo_id) if dst_yolo_id is not None else None,
        "source_yolo_pos": src_yolo_pos,  # Index in face_coordinates list
        "destination_yolo_pos": dst_yolo_pos,
        "face_coordinates": [
            {
                "id": int(face_id),
                "bbox": [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
            } for box, face_id in zip(boxes, face_ids)
        ]
    }

    # Save image
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(args.output_dir, f"{base_name}_replicated_{args.src_index}_to_{args.dst_index}.jpg")
    cv2.imwrite(out_path, result)
    print(f"[INFO] Saved replicated face image: {out_path}")

    # Save metadata as JSON
    json_path = os.path.join(args.output_dir, f"{base_name}_replicated_{args.src_index}_to_{args.dst_index}.json")
    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    print(f"[INFO] Saved metadata: {json_path}")

# -----------------------------
# Main
# -----------------------------
def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    # Load models
    if not os.path.exists(args.yolo_weights):
        raise FileNotFoundError(f"YOLO weights not found: {args.yolo_weights}")
    face_model = YOLO(args.yolo_weights)

    insight_app = insightface.app.FaceAnalysis(name="buffalo_l")
    # ctx_id -1 -> CPU, 0 -> first GPU
    ctx_id = -1 if args.device == "cpu" else 0
    insight_app.prepare(ctx_id=ctx_id, det_size=(640, 640))

    # List all image files in the input directory
    if not os.path.isdir(args.input_dir):
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")
    
    image_files = [f for f in os.listdir(args.input_dir) if f.lower().endswith(IMAGE_EXTENSIONS)]
    if not image_files:
        print(f"[INFO] No image files found in {args.input_dir}")
        return

    for image_file in image_files:
        image_path = os.path.join(args.input_dir, image_file)
        process_image(image_path, face_model, insight_app, args)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--yolo-weights", type=str, default=MODEL_PATH,
                   help="Path to YOLOv8-face weights (.pt)")
    p.add_argument("--input-dir", type=str, default=INPUT_DIR,
                   help="Input directory containing images")
    p.add_argument("--output-dir", type=str, default=OUTPUT_DIR,
                   help="Directory to save results")
    p.add_argument("--src-index", type=int, default=0,
                   help="Index of source face (default=0, leftmost after sorting)")
    p.add_argument("--dst-index", type=int, default=1,
                   help="Index of destination face (default=1, second leftmost after sorting)")
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"],
                   help="Device for InsightFace: 'cpu' or 'cuda'")
    args = p.parse_args()
    main(args)
