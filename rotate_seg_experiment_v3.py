"""
Multi-angle rotation detection experiment v3 - IMPROVED MERGE LOGIC.
Runs SAM3 on each rotated image, deduplicates against existing detections,
and merges cross-boundary objects at each step.

Directory convention (v3 parity):
- <case-dir>/masks/origin                 原图检测 mask
- <case-dir>/masks/masks_<angle>          各角度 SAM3 输出 mask
- <case-dir>/results/                     旋转全景图、每角度可视化、最终可视化/JSON
- <case-dir>/results/masks_<angle>        各角度 mask 回转到原坐标系后的 mask
"""

import os
import sys
import json
import argparse
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panorama_utils import (
    rotate_panorama, rotate_mask, regenerate_bbox_from_mask, 
    compute_iou_mask, draw_detections_with_masks, visualize_merged_detections, 
    merge_cross_boundary_objects, deduplicate_detections
)


def json_serializer(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    raise TypeError(f'Type {type(obj)} not serializable')


def load_detections(detections_path):
    with open(detections_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_mask(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    return mask


def draw_detections(image, detections, color=(0, 255, 0), thickness=2, show_id=True):
    vis = image.copy()
    for det in detections:
        bbox = det.get('bbox_xyxy', [])
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = map(int, bbox)
        category = det.get('category', 'unknown')
        confidence = det.get('confidence', 0)
        group_id = det.get('group_id', '?')
        source = det.get('_source', 'unknown')

        if show_id:
            label = f"G:{group_id} {confidence:.2f} [{source}]"
        else:
            label = f"{category} {confidence:.2f}"

        font_scale = 0.35
        font_thickness = 1
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)

        original_bboxes = det.get('original_bboxes', [])
        merge_type = det.get('merge_type')

        if merge_type == 'cross_boundary' and len(original_bboxes) >= 2:
            # Draw two separate boxes for cross-boundary objects
            for part_idx, part_bbox in enumerate(original_bboxes):
                if len(part_bbox) != 4:
                    continue
                px1, py1, px2, py2 = map(int, part_bbox)
                cv2.rectangle(vis, (px1, py1), (px2, py2), color, thickness)
                if part_idx == 0:
                    cv2.rectangle(vis, (px1, py1 - th - 6), (px1 + tw + 4, py1), color, -1)
                    cv2.putText(vis, label, (px1 + 2, py1 - 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thickness)
        else:
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
            cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(vis, label, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thickness)

    return vis


def run_sam3_on_image(image, results_dir, angle_str, case_masks_dir, prompt="table", confidence=0.5, model_path=None, device="auto"):
    """Run SAM3 detection on a rotated panorama.

    - Temporary rotated panorama is written into ``results_dir`` (removed after SAM3).
    - SAM3 per-angle JSON and visualization are stored under ``results_dir``.
    - SAM3 per-angle masks are stored under ``case_masks_dir/masks_<angle>``.
    """
    print(f"    Running SAM3 detection...")

    temp_path = os.path.join(results_dir, f"temp_{angle_str}.png")
    cv2.imwrite(temp_path, image)

    angle_masks_dir = os.path.join(case_masks_dir, f"masks_{angle_str}")
    os.makedirs(angle_masks_dir, exist_ok=True)

    cmd = f'.venv\\Scripts\\python.exe segmentation.py --panorama "{temp_path}" --prompts {prompt} --output "{results_dir}/{angle_str}_sam3.json" --visualize "{results_dir}/{angle_str}_sam3_vis.jpg" --save-masks --masks-dir "{angle_masks_dir}" --confidence {confidence}'
    if model_path:
        cmd += f' --model-path "{model_path}"'
    if device != "auto":
        cmd += f' --device {device}'

    os.system(cmd)

    if os.path.exists(temp_path):
        os.remove(temp_path)

    json_path = os.path.join(results_dir, f"{angle_str}_sam3.json")
    if os.path.exists(json_path):
        return load_detections(json_path)
    return None


def merge_detections(all_detections, iou_threshold=0.3):
    """Merge detections using mask IoU.

    All masks should already be rotated back to the original coordinate system.
    """
    print(f"\nMerging {len(all_detections)} total detections with IoU threshold {iou_threshold}...")

    if not all_detections:
        return []

    merged = []
    used = set()

    for i, det_i in enumerate(all_detections):
        if i in used:
            continue

        group = [det_i]
        used.add(i)

        mask_i_path = det_i.get('_original_mask_path')
        mask_i = load_mask(mask_i_path) if mask_i_path else None

        for j, det_j in enumerate(all_detections):
            if j in used:
                continue

            mask_j_path = det_j.get('_original_mask_path')
            mask_j = load_mask(mask_j_path) if mask_j_path else None

            if mask_i is not None and mask_j is not None and mask_i.shape == mask_j.shape:
                iou = compute_iou_mask(mask_i, mask_j)
                if iou > iou_threshold:
                    group.append(det_j)
                    used.add(j)
                    print(f"    Matched: group {det_i.get('group_id')} ({det_i.get('_source')}) with group {det_j.get('group_id')} ({det_j.get('_source')}) - IoU={iou:.3f}")

        best = max(group, key=lambda d: d.get('confidence', 0))
        merged_det = best.copy()
        merged_det['merge_count'] = len(group)
        merged_det['merged_from_sources'] = list(set(d.get('_source', 'unknown') for d in group))

        for key in ['_rotated_mask_path', '_original_mask_path', '_source', '_rotation']:
            merged_det.pop(key, None)

        merged.append(merged_det)

    print(f"  Merged into {len(merged)} unique objects")
    return merged


def process_rotation_angle(panorama, yaw, pitch, roll, angle_str,
                           result_detections, args, case_masks_dir, results_masks_dir, image_size):
    """Process a single rotation angle.

    1. Rotate panorama.
    2. Run SAM3 detection.
    3. Rotate masks back to original coordinates.
    4. Run cross-boundary merge on the angle detections.
    5. Deduplicate against existing detections.
    6. Add only truly new objects.
    """
    results_dir = args.output_dir

    # 1. Rotate panorama
    rotated = rotate_panorama(panorama, yaw=yaw, pitch=pitch, roll=roll)
    cv2.imwrite(os.path.join(results_dir, f"rotated_{angle_str}.png"), rotated)

    # 2. Run SAM3 on rotated image
    sam3_results = run_sam3_on_image(
        rotated, results_dir, angle_str,
        case_masks_dir=case_masks_dir,
        prompt=args.prompt, confidence=args.confidence,
        model_path=args.model_path, device=args.device
    )

    if not sam3_results or 'detections' not in sam3_results:
        print(f"    No detections from SAM3 on {angle_str}")
        return []

    print(f"    SAM3 found {len(sam3_results['detections'])} objects on rotated image")

    # 3. Rotate masks back to original coordinates
    sam3_masks_dir = os.path.join(case_masks_dir, f"masks_{angle_str}")
    rotated_back_dets = []

    for j, det in enumerate(sam3_results['detections']):
        det_copy = det.copy()
        det_copy['group_id'] = f"sam3_{angle_str}_{j}"
        det_copy['_source'] = f'sam3_{angle_str}'
        det_copy['_rotation'] = (yaw, pitch, roll)

        mask_path = det.get('mask_path')
        if mask_path:
            mask_filename = os.path.basename(mask_path)
            sam3_mask_path = os.path.join(sam3_masks_dir, mask_filename)
            if os.path.exists(sam3_mask_path):
                rotated_mask = load_mask(sam3_mask_path)
                original_coord_mask = rotate_mask(rotated_mask, yaw=-yaw, pitch=-pitch, roll=-roll)

                orig_mask_name = f"sam3_{angle_str}_obj{j}_origcoords.png"
                orig_mask_path = os.path.join(results_masks_dir, orig_mask_name)
                cv2.imwrite(orig_mask_path, original_coord_mask)

                det_copy['_original_mask_path'] = orig_mask_path
                det_copy['_rotated_mask_path'] = sam3_mask_path
                det_copy['mask_path'] = f"results/masks_{angle_str}/{orig_mask_name}"

                # Regenerate bbox from the rotated-back mask (now in original coords)
                mask_binary = (original_coord_mask > 127).astype(np.uint8)
                mask_pixels = np.where(mask_binary > 0)
                if len(mask_pixels[0]) > 0:
                    mx1 = int(mask_pixels[1].min())
                    my1 = int(mask_pixels[0].min())
                    mx2 = int(mask_pixels[1].max())
                    my2 = int(mask_pixels[0].max())
                    # Check if mask wraps around panorama boundary
                    has_left = mx1 < 10
                    has_right = mx2 > image_size[0] - 10
                    if has_left and has_right:
                        det_copy['bbox_xyxy'] = [0.0, float(my1), float(image_size[0]), float(my2)]
                        # Extract per-side contours for split-box visualization
                        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        side_bboxes = []
                        for contour in contours:
                            cx, cy, cw, ch = cv2.boundingRect(contour)
                            if cw >= 1 and ch >= 1:
                                side_bboxes.append([float(cx), float(cy), float(cx + cw), float(cy + ch)])
                        if len(side_bboxes) >= 2:
                            det_copy['merge_type'] = 'cross_boundary'
                            det_copy['original_bboxes'] = side_bboxes
                    else:
                        det_copy['bbox_xyxy'] = [float(mx1), float(my1), float(mx2), float(my2)]

        rotated_back_dets.append(det_copy)

    # 4. Run cross-boundary merge on new detections
    print(f"    Running cross-boundary merge on {angle_str} detections...")
    new_dets, cross_merge_info = merge_cross_boundary_objects(
        rotated_back_dets, case_masks_dir, image_size
    )
    if cross_merge_info:
        print(f"    Merged {len(cross_merge_info)} cross-boundary pair(s) in {angle_str}")

    # 5. Deduplicate against existing detections
    print(f"    Deduplicating against existing {len(result_detections)} detections...")
    unique_new, replaced_existing = deduplicate_detections(
        result_detections, new_dets, case_masks_dir, iou_threshold=args.iou_threshold
    )

    # 6. Handle replaced existing detections (boundary-split objects)
    if replaced_existing:
        print(f"    Replacing {len(replaced_existing)} existing detections with more complete versions")
        for idx in sorted(replaced_existing, reverse=True):
            removed = result_detections.pop(idx)
            print(f"      Removed existing detection {removed.get('id', '?')} (replaced by newer, more complete detection)")

    # 7. Add only truly new objects
    if unique_new:
        print(f"    Added {len(unique_new)} NEW objects from {angle_str}")
        result_detections.extend(unique_new)

        vis = draw_detections(rotated, sam3_results['detections'], color=(0, 0, 255))
        cv2.imwrite(os.path.join(results_dir, f"{angle_str}_sam3_vis.png"), vis)
    else:
        print(f"    No new objects found from {angle_str}")

    return unique_new


def main():
    parser = argparse.ArgumentParser(description="Multi-angle rotation detection experiment v3 - Improved merge")
    parser.add_argument("--panorama", required=True, help="Panorama image path")
    parser.add_argument("--detections", required=True, help="Base detection JSON path")
    parser.add_argument("--case-dir", default="rotate_seg/results_v3", help="Case root directory (<case-dir>/masks and <case-dir>/results)")
    parser.add_argument("--output-dir", default=None, help="Results directory (defaults to <case-dir>/results)")
    parser.add_argument("--angles", default="0,30,0;0,-30,0;180,0,0",
                        help="Additional rotation angles (excluding original)")
    parser.add_argument("--iou-threshold", type=float, default=0.3, help="IoU threshold")
    parser.add_argument("--prompt", default="table", help="Detection prompt")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--model-path", default=None, help="SAM3 model path")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--min-confidence", type=float, default=0.6, help="Minimum confidence threshold for final output (default: 0.6)")
    parser.add_argument("--final-dir", default=None, help="Final output directory (defaults to <case-dir>/results/final)")
    parser.add_argument("--skip-redetect", action="store_true",
                        help="Skip SAM3 re-detection (only rotate existing masks, no new object detection)")

    args = parser.parse_args()

    case_dir = args.case_dir
    results_dir = args.output_dir or os.path.join(case_dir, "results")
    case_masks_dir = os.path.join(case_dir, "masks")
    os.makedirs(case_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(case_masks_dir, "origin"), exist_ok=True)
    final_dir = args.final_dir or os.path.join(results_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    args.output_dir = results_dir
    args._final_dir = final_dir

    print(f"Loading panorama: {args.panorama}")
    panorama = cv2.imread(args.panorama)
    h, w = panorama.shape[:2]
    print(f"  Size: {w}x{h}")

    print(f"Loading base detections: {args.detections}")
    detections_data = load_detections(args.detections)
    source_dir = os.path.dirname(os.path.abspath(args.detections))

    rotations = []
    for angle_str in args.angles.split(';'):
        parts = angle_str.strip().split(',')
        if len(parts) == 3:
            rotations.append((float(parts[0]), float(parts[1]), float(parts[2])))

    print(f"\nPlan:")
    print(f"  1. Process original detections (from {args.detections})")
    print(f"  1.5. Cross-boundary merge on original detections")
    for i, (y, p, r) in enumerate(rotations):
        print(f"  {i+2}. Rotate yaw={y}, pitch={p}, roll={r}, run SAM3, deduplicate, add new objects")
    print(f"  {len(rotations)+2}. Final output")

    image_size = (w, h)
    masks_dir = case_masks_dir

    # ------------------------------------------------------------------
    # Step 1: Process original detections
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"[Step 1] Processing original detections...")
    print(f"{'='*60}")

    original_dets = detections_data.get('detections', [])

    for det in original_dets:
        mask_path = det.get('mask_path')
        if mask_path:
            base_name = os.path.basename(mask_path)
            full_mask_path = os.path.join(source_dir, mask_path)
            if not os.path.exists(full_mask_path):
                candidate = os.path.join(case_masks_dir, "origin", base_name)
                if os.path.exists(candidate):
                    full_mask_path = candidate
            det['_original_mask_path'] = full_mask_path
            det['_rotated_mask_path'] = full_mask_path

    print(f"  Loaded {len(original_dets)} original detections")

    # ------------------------------------------------------------------
    # Step 1.5: Cross-boundary merge for original detections
    # ------------------------------------------------------------------
    print(f"\n  Cross-boundary merge check...")
    result_detections, cross_merge_info = merge_cross_boundary_objects(
        original_dets, masks_dir, image_size
    )
    if cross_merge_info:
        print(f"  Merged {len(cross_merge_info)} cross-boundary pair(s)")
    else:
        print(f"  No cross-boundary merges needed")

    for det in result_detections:
        det['_source'] = 'original'
        det['_rotation'] = (0, 0, 0)

    vis_original = draw_detections(panorama, result_detections, color=(0, 255, 0))
    cv2.imwrite(os.path.join(results_dir, "original_detections.png"), vis_original)
    print(f"  Found {len(result_detections)} objects in original image")

    new_objects_per_angle = {}

    # ------------------------------------------------------------------
    # Step 2-N: Process rotated images
    # ------------------------------------------------------------------
    for i, (yaw, pitch, roll) in enumerate(rotations):
        angle_str = f"yaw{int(yaw)}_pitch{int(pitch)}_roll{int(roll)}"
        print(f"\n{'='*60}")
        print(f"[Step {i+2}] Rotation: yaw={yaw}, pitch={pitch}, roll={roll}")
        print(f"{'='*60}")

        os.makedirs(os.path.join(results_dir, f"masks_{angle_str}"), exist_ok=True)

        if args.skip_redetect:
            print("    Skipping SAM3 re-detection (skip_redetect=True)")
            print("    No new objects will be detected from this angle")
            new_objects_per_angle[angle_str] = 0
            continue

        new_objects = process_rotation_angle(
            panorama, yaw, pitch, roll, angle_str,
            result_detections, args, case_masks_dir, os.path.join(results_dir, f"masks_{angle_str}"), image_size
        )
        new_objects_per_angle[angle_str] = len(new_objects)

    # ------------------------------------------------------------------
    # Final step: Output results
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"[Final Step] Output results...")
    print(f"{'='*60}")

    output_detections = []
    for new_id, det in enumerate(result_detections):
        det_copy = det.copy()
        for key in ['_rotated_mask_path', '_original_mask_path', '_source', '_rotation', '_replaces_id']:
            det_copy.pop(key, None)
        if det.get('_original_mask_path'):
            det_copy['mask_path'] = os.path.relpath(det['_original_mask_path'], case_dir).replace("\\", "/")
        det_copy['id'] = new_id
        output_detections.append(det_copy)

    merged_data = {
        "panorama_size": [w, h],
        "panorama_path": args.panorama,
        "case_dir": case_dir,
        "results_dir": results_dir,
        "rotation_angles": [(0, 0, 0)] + rotations,
        "iou_threshold": args.iou_threshold,
        "coverage_threshold": 0.85,
        "detections": output_detections,
        "summary": {
            "original_objects": len(original_dets),
            "after_cross_boundary_merge": len(result_detections) - sum(new_objects_per_angle.values()),
            "new_objects_per_angle": new_objects_per_angle,
            "total_new_objects": sum(new_objects_per_angle.values()),
            "final_unique_objects": len(output_detections)
        }
    }

    merged_json_path = os.path.join(results_dir, "merged_detections.json")
    with open(merged_json_path, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=2, default=json_serializer)
    print(f"\nMerged detections saved to: {merged_json_path}")

    # Generate final filtered results
    final_dets, excluded_ids = generate_final_results(
        panorama, output_detections, case_dir, final_dir, case_masks_dir, args.min_confidence
    )

    vis_merged = visualize_merged_detections(panorama, output_detections,
                                            masks_dir=case_masks_dir,
                                            alpha=0.3, draw_boxes=True)
    cv2.imwrite(os.path.join(results_dir, "merged_visualization.png"), vis_merged)

    vis_merged_mask_only = visualize_merged_detections(panorama, output_detections,
                                                       masks_dir=case_masks_dir,
                                                       alpha=0.3, draw_boxes=False)
    cv2.imwrite(os.path.join(results_dir, "merged_visualization_mask_only.png"), vis_merged_mask_only)

    vis_merged_nomask = draw_detections(panorama, output_detections, color=(0, 255, 0))
    cv2.imwrite(os.path.join(results_dir, "merged_visualization_nomask.png"), vis_merged_nomask)

    generate_report(output_detections, args, rotations, new_objects_per_angle, original_dets, final_dets, excluded_ids)

    print(f"\n{'='*60}")
    print(f"EXPERIMENT COMPLETE")
    print(f"{'='*60}")
    print(f"Case directory: {case_dir}")
    print(f"Results directory: {results_dir}")
    print(f"Original detections: {len(original_dets)}")
    print(f"After cross-boundary merge: {len(result_detections) - sum(new_objects_per_angle.values())}")
    for angle, count in new_objects_per_angle.items():
        print(f"New from {angle}: {count}")
    print(f"Final unique objects: {len(output_detections)}")
    print(f"Results saved to: {results_dir}")


def generate_final_results(panorama, output_detections, case_dir, final_dir, case_masks_dir, min_confidence):
    """
    Generate final filtered results with confidence threshold.
    
    Args:
        panorama: panorama image
        output_detections: list of all merged detections
        case_dir: case root directory
        final_dir: final output directory
        case_masks_dir: masks directory
        min_confidence: minimum confidence threshold
    
    Returns:
        filtered_dets: list of filtered and renumbered detections
        excluded_ids: list of (old_id, category, confidence) for excluded detections
    """
    print(f"\n{'='*60}")
    print(f"[Final Filtering] Applying min_confidence={min_confidence}")
    print(f"{'='*60}")
    
    # Separate filtered and excluded
    filtered_dets = []
    excluded = []
    for det in output_detections:
        if det.get('confidence', 0) >= min_confidence:
            filtered_dets.append(det)
        else:
            excluded.append((det.get('id', '?'), det.get('category', '?'), det.get('confidence', 0)))
    
    print(f"  Total detections: {len(output_detections)}")
    print(f"  Passed threshold: {len(filtered_dets)}")
    print(f"  Excluded: {len(excluded)}")
    if excluded:
        for old_id, cat, conf in excluded:
            print(f"    Excluded ID:{old_id} ({cat}, conf={conf:.3f})")
    
    # Renumber IDs and copy masks
    final_detections = []
    for new_id, det in enumerate(filtered_dets):
        det_copy = det.copy()
        old_id = det_copy.get('id', '?')
        det_copy['id'] = new_id
        det_copy['_old_id'] = old_id
        
        # Find and copy mask
        mask_path = None
        # Try _original_mask_path first
        if det.get('_original_mask_path') and os.path.exists(det['_original_mask_path']):
            mask_path = det['_original_mask_path']
        # Try resolving mask_path relative to case_dir
        elif det.get('mask_path'):
            candidate = os.path.join(case_dir, det['mask_path'])
            if os.path.exists(candidate):
                mask_path = candidate
        
        # Copy mask to final directory
        final_mask_name = f"final_mask_{new_id}.png"
        final_mask_path = os.path.join(final_dir, final_mask_name)
        if mask_path and os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                cv2.imwrite(final_mask_path, mask)
                det_copy['mask_path'] = f"results/final/{final_mask_name}"
                print(f"    ID:{new_id} (was {old_id}): mask saved to {final_mask_name}")
            else:
                det_copy['mask_path'] = None
                print(f"    ID:{new_id} (was {old_id}): WARNING - could not read mask from {mask_path}")
        else:
            det_copy['mask_path'] = None
            print(f"    ID:{new_id} (was {old_id}): WARNING - no mask found")
        
        # Clean internal fields
        for key in ['_rotated_mask_path', '_original_mask_path', '_source', '_rotation', '_replaces_id', '_old_id']:
            det_copy.pop(key, None)
        
        final_detections.append(det_copy)
    
    # Create final_detections.json
    final_data = {
        "panorama_size": [panorama.shape[1], panorama.shape[0]],
        "panorama_path": os.path.basename(case_dir) + ".png",
        "case_dir": case_dir,
        "final_dir": final_dir,
        "min_confidence": min_confidence,
        "detections": final_detections,
        "summary": {
            "total_before_filter": len(output_detections),
            "total_after_filter": len(final_detections),
            "excluded_count": len(excluded),
            "excluded_ids": [{"old_id": eid, "category": cat, "confidence": conf} for eid, cat, conf in excluded]
        }
    }
    
    final_json_path = os.path.join(final_dir, "final_detections.json")
    with open(final_json_path, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=2, default=json_serializer)
    print(f"\nFinal detections saved to: {final_json_path}")
    
    # Generate visualizations
    if final_detections:
        # Mask only visualization
        vis_mask_only = visualize_merged_detections(panorama, final_detections,
                                                    masks_dir=final_dir,
                                                    alpha=0.3, draw_boxes=False)
        cv2.imwrite(os.path.join(final_dir, "final_visualization_mask_only.png"), vis_mask_only)
        
        # Mask + bbox visualization
        vis_with_boxes = visualize_merged_detections(panorama, final_detections,
                                                     masks_dir=final_dir,
                                                     alpha=0.3, draw_boxes=True)
        cv2.imwrite(os.path.join(final_dir, "final_visualization.png"), vis_with_boxes)
        
        # No mask visualization
        vis_nomask = draw_detections(panorama, final_detections, color=(0, 255, 0))
        cv2.imwrite(os.path.join(final_dir, "final_visualization_nomask.png"), vis_nomask)
        
        # Individual object images
        for det in final_detections:
            obj_id = det['id']
            mask_path = os.path.join(case_dir, det['mask_path']) if det.get('mask_path') else None
            if mask_path and os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    # Create individual overlay
                    overlay = panorama.copy()
                    color_mask = np.zeros_like(overlay)
                    color_mask[:] = (0, 255, 0)  # Green
                    mask_bool = mask > 127
                    overlay[mask_bool] = cv2.addWeighted(
                        overlay[mask_bool], 0.6,
                        color_mask[mask_bool], 0.4, 0
                    )
                    cv2.imwrite(os.path.join(final_dir, f"final_object_{obj_id}.png"), overlay)
        
        print(f"Final visualizations saved to: {final_dir}")
    else:
        print(f"  No detections passed the confidence threshold!")
    
    return final_detections, excluded


def generate_report(merged, args, rotations, new_objects_per_angle, original_dets, final_dets=None, excluded_ids=None):
    report_path = os.path.join(args.output_dir, "comparison_report.md")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Multi-angle Rotation Detection Report v3 (Improved Merge)\n\n")
        f.write("## Experiment Design\n")
        f.write("This experiment tests the hypothesis that rotating a panorama can reveal\n")
        f.write("objects that are difficult to detect in the original orientation, particularly:\n")
        f.write("- Objects near the poles (extreme pitch)\n")
        f.write("- Objects split across the panorama boundary (±180° longitude)\n\n")
        f.write("**Key improvement**: Each rotation angle independently detects new objects,\n")
        f.write("deduplicates against existing results, and merges cross-boundary objects.\n\n")

        f.write(f"## Configuration\n")
        f.write(f"- Panorama: {args.panorama}\n")
        f.write(f"- Case directory: {args.case_dir}\n")
        f.write(f"- Results directory: {args.output_dir}\n")
        f.write(f"- Detection prompt: {args.prompt}\n")
        f.write(f"- IoU threshold: {args.iou_threshold}\n")
        f.write(f"- Angles tested: original + {len(rotations)} rotations\n\n")

        f.write(f"## Results Summary\n")
        f.write(f"- Original detections: {len(original_dets)}\n")
        for angle, count in new_objects_per_angle.items():
            f.write(f"- New from {angle}: {count}\n")
        f.write(f"- Final unique objects: {len(merged)}\n")
        if final_dets is not None:
            f.write(f"- After confidence filter (>= {args.min_confidence}): {len(final_dets)}\n\n")
        else:
            f.write("\n")

        # Final Filtering section
        if final_dets is not None and excluded_ids is not None:
            f.write("## Final Filtering\n\n")
            f.write(f"- **Min confidence threshold**: {args.min_confidence}\n")
            f.write(f"- **Detections before filter**: {len(merged)}\n")
            f.write(f"- **Detections after filter**: {len(final_dets)}\n")
            f.write(f"- **Excluded count**: {len(excluded_ids)}\n")
            if excluded_ids:
                f.write(f"- **Excluded detections**:\n")
                for eid, cat, conf in excluded_ids:
                    f.write(f"  - ID:{eid} ({cat}, confidence={conf:.3f})\n")
            f.write(f"- **Final output directory**: {args._final_dir}\n\n")

        f.write("## All Objects (before confidence filter)\n\n")
        for i, det in enumerate(merged):
            cat = det.get('category', 'unknown')
            conf = det.get('confidence', 0)
            bbox = det.get('bbox_xyxy', [])
            center = det.get('center_spherical', [])

            f.write(f"### Object {i+1}: {cat}\n")
            f.write(f"- **Confidence**: {conf:.3f}\n")
            f.write(f"- **BBox**: [{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]\n")
            if center:
                f.write(f"- **Center (lon, lat)**: ({center[0]:.1f}°, {center[1]:.1f}°)\n")

            merge_type = det.get("merge_type")
            if merge_type == "cross_boundary":
                merged_from = det.get("merged_from", [])
                f.write(f"- **Merge type**: Cross-boundary merge (IDs: {merged_from})\n")
            f.write("\n")

        # Final Objects section
        if final_dets is not None:
            f.write("## Final Objects (after confidence filter)\n\n")
            for i, det in enumerate(final_dets):
                cat = det.get('category', 'unknown')
                conf = det.get('confidence', 0)
                bbox = det.get('bbox_xyxy', [])
                mask_path = det.get('mask_path', 'N/A')
                merge_type = det.get('merge_type', '')
                original_bboxes = det.get('original_bboxes', [])
                f.write(f"### Object {i}: {cat}\n")
                f.write(f"- **Confidence**: {conf:.3f}\n")
                f.write(f"- **BBox**: [{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]\n")
                if merge_type == 'cross_boundary' and len(original_bboxes) >= 2:
                    f.write(f"- **Cross-boundary**: Yes (split into {len(original_bboxes)} parts)\n")
                    for bi, b in enumerate(original_bboxes):
                        f.write(f"  - Part {bi}: [{b[0]:.0f}, {b[1]:.0f}, {b[2]:.0f}, {b[3]:.0f}]\n")
                f.write(f"- **Mask**: {mask_path}\n\n")

    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()










