#!/usr/bin/env python3
"""CrowdFake: unified random-face bounding-box corruption for FR, FM and CR.
Install: pip install numpy opencv-python imagecorruptions tqdm
Run: python crowdfake_corruptions.py --dataset-root /path/to/CrowdFake
"""
import argparse
import hashlib
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

FOLDERS = {'FR': 'replicated_groupphotos', 'FM': 'morphed_groupphotos',
           'CR': 'synthetic_groupphotos'}
CORRUPTION_GROUPS = {
    'noise': ['gaussian_noise', 'shot_noise', 'impulse_noise'],
    'blur': ['defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur'],
    'environmental': ['fog', 'frost', 'snow'],
    'geometric': ['elastic_transform'],
    'digital': ['brightness', 'contrast', 'pixelate', 'jpeg_compression'],
}
MIN_CROP_SIZE = 32


def first(*values):
    return next((v for v in values if v is not None), None)


def same(a, b):
    return a is not None and b is not None and str(a) == str(b)


def parse_bbox(raw, w, h):
    try:
        if isinstance(raw, dict):
            keys = ('x1', 'y1', 'x2', 'y2') if 'x1' in raw else ('0', '1', '2', '3')
            raw = [raw[k] for k in keys]
        x1, y1, x2, y2 = map(lambda x: int(float(x)), raw)
        box = (max(0, x1), max(0, y1), min(w, x2), min(h, y2))
        return box if box[0] < box[2] and box[1] < box[3] else None
    except (TypeError, ValueError, KeyError, OverflowError):
        return None


def faces_from(data, w, h):
    raw = data.get('face_coordinates', []) if isinstance(data, dict) else data
    entries = raw.items() if isinstance(raw, dict) else enumerate(raw) if isinstance(raw, list) else []
    faces = []
    for key, face in entries:
        if not isinstance(face, dict):
            continue
        bbox = parse_bbox(face.get('bbox'), w, h)
        if bbox is None:
            continue
        faces.append({'id': face.get('id'),
                      'index': first(face.get('dst_index'), face.get('face_index'), face.get('index'), key),
                      'bbox': bbox, 'source': face.get('source')})
    return faces


def select_face(data, kind, w, h, rng, fallback):
    faces = faces_from(data, w, h)
    meta = data if isinstance(data, dict) else {}
    def excluded(face, role, default_index):
        track = meta.get(role + '_yolo_track_id')
        index = first(meta.get(role + '_face_index'), default_index)
        bbox = parse_bbox(meta.get(role + '_bbox'), w, h)
        return (same(face['id'], track) or same(face['index'], index)
                or (track is None and same(face['id'], index))
                or (bbox is not None and face['bbox'] == bbox))
    if kind == 'CR':
        eligible = [f for f in faces if str(f['source']).lower() != 'replicated'
                    and not excluded(f, 'destination', 0)]
    else:
        eligible = [f for f in faces if not excluded(f, 'source', 0)
                    and not excluded(f, 'destination', 1)]
    if eligible:
        return rng.choice(eligible), 'random_other_face'
    if fallback == 'any-face' and faces:
        return rng.choice(faces), 'any_face_fallback'
    return None, 'no_eligible_face'


def process_image(task):
    from imagecorruptions import corrupt
    kind, image_path, output_root, seed, fallback = task
    image_path = Path(image_path)
    base = image_path.stem
    try:
        data = json.loads(image_path.with_suffix('.json').read_text())
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError('Unreadable image')
        h, w = img.shape[:2]
        stable_seed = int.from_bytes(hashlib.sha256(f'{seed}:{kind}:{base}'.encode()).digest()[:4], 'big')
        rng = random.Random(stable_seed)
        np.random.seed(stable_seed)
        face, selection = select_face(data, kind, w, h, rng, fallback)
        if face is None:
            return (0, 0, f'{kind}/{base}: no eligible face; skipped')
        x1, y1, x2, y2 = face['bbox']
        crop = img[y1:y2, x1:x2].copy()
        ch, cw = crop.shape[:2]
        size = (max(cw, MIN_CROP_SIZE), max(ch, MIN_CROP_SIZE))
        prepared = cv2.resize(crop, size) if size != (cw, ch) else crop
        # imagecorruptions expects RGB, whereas OpenCV reads BGR.
        prepared = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)
    except Exception as exc:
        return (0, 0, f'{kind}/{base}: {exc}')
    success = failed = 0
    for group, names in CORRUPTION_GROUPS.items():
        directory = Path(output_root) / FOLDERS[kind] / group
        for name in names:
            for severity in range(1, 6):
                stem = f'{base}__{name}__{severity}'
                out = directory / (stem + '.jpg')
                annotation = directory / (stem + '.json')
                record = dict(data) if isinstance(data, dict) else {'face_coordinates': data}
                record.update(original_image_path=str(image_path), corrupted_image_path=str(out),
                              manipulation_type=kind)
                info = {'group': group, 'type': name, 'severity': severity,
                        'applied_to': selection, 'corrupted_face_index': face['index'],
                        'yolo_track_id': face['id'], 'corrupted_face_source': face['source'],
                        'corruption_coordinates': dict(zip(('x1','y1','x2','y2'), face['bbox']))}
                record['corruption_applied'] = info
                try:
                    result = corrupt(prepared.copy(), corruption_name=name, severity=severity)
                    result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
                    if size != (cw, ch):
                        result = cv2.resize(result, (cw, ch))
                    output = img.copy()
                    output[y1:y2, x1:x2] = result
                    if not cv2.imwrite(str(out), output):
                        raise OSError('Could not write image')
                    info['status'] = 'success'
                    success += 1
                except Exception as exc:
                    info.update(status='failed', error_message=str(exc))
                    record['corrupted_image_path'] = None
                    failed += 1
                annotation.write_text(json.dumps(record, indent=2))
    return success, failed, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=Path('.'))
    parser.add_argument('--output-dir', type=Path, default=Path('corrupted_groupphotos'))
    parser.add_argument('--manipulations', nargs='+', choices=list(FOLDERS), default=list(FOLDERS))
    for kind in FOLDERS:
        parser.add_argument('--' + kind.lower() + '-dir', type=Path, help='Override input folder')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 1)-2))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fallback', choices=['skip', 'any-face'], default='skip',
                        help='Skip images without an eligible face, or explicitly allow another face')
    parser.add_argument('--limit', type=int, help='Process at most N images per manipulation (testing)')
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error('workers and limit must be positive')
    try:
        import imagecorruptions
    except ImportError:
        parser.exit(1, 'Install dependencies: pip install numpy opencv-python imagecorruptions tqdm\n')
    tasks = []
    for kind in dict.fromkeys(args.manipulations):
        directory = getattr(args, kind.lower() + '_dir') or args.dataset_root / FOLDERS[kind]
        if not directory.is_dir():
            parser.error(f'Input folder not found: {directory}')
        paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'})
        if args.limit is not None:
            paths = paths[:args.limit]
        for group in CORRUPTION_GROUPS:
            (args.output_dir / FOLDERS[kind] / group).mkdir(parents=True, exist_ok=True)
        tasks.extend((kind, str(p), str(args.output_dir), args.seed, args.fallback) for p in paths)
        print(f'{kind}: {len(paths)} input images')
    from tqdm import tqdm
    ok = bad = skipped = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for success, failed, warning in tqdm(pool.map(process_image, tasks), total=len(tasks)):
            ok += success
            bad += failed
            if warning:
                skipped += 1
                tqdm.write(warning)
    print(f'Successful images: {ok}; failed variants: {bad}; skipped inputs: {skipped}')
    print(f'Expected maximum: {len(tasks)*75}; output: {args.output_dir}')
    return int(bool(bad or skipped))


if __name__ == '__main__':
    raise SystemExit(main())
