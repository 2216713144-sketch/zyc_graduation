"""Offline diagnosis of scan710 exposed_floor visibility and monocular verification failure."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
from pyhocon import ConfigFactory
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / 'code'
FLOOR_VIEWS = (4, 9, 13)
EPS = 1e-6


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--experiment',
        type=Path,
        default=REPO_ROOT / 'exp' / 'scan710_plane_200_s7',
        help='Reference experiment directory containing status.json, data_manifest.json, and plane_regions.json.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'exp' / 'scan710_floor_diagnosis',
        help='Output directory for summary.json and diagnostic figure.',
    )
    return parser.parse_args()


def load_verified_dataset(exp_root):
    status = json.loads((exp_root / 'status.json').read_text(encoding='utf-8-sig'))
    verified_dir = Path(status['arms']['verified']['directory'])
    conf = ConfigFactory.parse_file(str(verified_dir / 'runconf.conf'))
    dataset_conf = dict(conf['dataset'])
    from datasets.scene_dataset import SceneDatasetDN

    aligned_conf = {**dataset_conf, 'mono_verify_views': False, 'mono_plane_regions': None}
    data_aligned = SceneDatasetDN(**aligned_conf)
    data_verified = SceneDatasetDN(**{**dataset_conf, 'mono_plane_regions': None})
    return conf, data_aligned, data_verified


def verify_manifest_and_scales(exp_root, scene_dir, n_images):
    manifest = json.loads((exp_root / 'data_manifest.json').read_text(encoding='utf-8-sig'))
    changed_files = []
    for entry in manifest:
        file_path = scene_dir / entry['file']
        if not file_path.exists():
            changed_files.append({'file': entry['file'], 'reason': 'missing'})
            continue
        actual = sha256(file_path.read_bytes()).hexdigest().upper()
        if actual != entry['sha256'].upper():
            changed_files.append({'file': entry['file'], 'reason': 'hash_mismatch', 'actual': actual})

    cam = np.load(scene_dir / 'cameras.npz')
    scale_mat_0 = cam['scale_mat_0'].astype(np.float64)
    scale = float(scale_mat_0[0, 0])
    all_scale_mats_equal = all(
        np.allclose(cam[f'scale_mat_{i}'].astype(np.float64), scale_mat_0) for i in range(n_images)
    )
    uniform_scale = bool(scale > 0 and np.allclose(scale_mat_0[:3, :3], np.eye(3) * scale) and all_scale_mats_equal)
    if not uniform_scale:
        raise ValueError('Expected uniform and consistent scale_mat across all views.')

    return {
        'manifest_file_count': len(manifest),
        'manifest_all_matched': len(changed_files) == 0,
        'changed_files': changed_files,
        'scene_scale_m_per_unit': scale,
        'uniform_scale_across_all_views': uniform_scale,
    }


def error_stats(pred_m, ref_m, valid_mask):
    n_total = int(len(ref_m))
    n_valid = int(valid_mask.sum())
    if n_valid == 0:
        return {
            'count': n_total,
            'valid_mono_count': 0,
            'invalid_mono_count': n_total,
        }
    signed_cm = (pred_m[valid_mask] - ref_m[valid_mask]) * 100.0
    abs_cm = np.abs(signed_cm)
    rel_pct = np.abs(pred_m[valid_mask] - ref_m[valid_mask]) / ref_m[valid_mask] * 100.0
    return {
        'count': n_total,
        'valid_mono_count': n_valid,
        'invalid_mono_count': n_total - n_valid,
        'median_signed_cm': float(np.median(signed_cm)),
        'mean_signed_cm': float(np.mean(signed_cm)),
        'p10_signed_cm': float(np.percentile(signed_cm, 10)),
        'p90_signed_cm': float(np.percentile(signed_cm, 90)),
        'median_abs_cm': float(np.median(abs_cm)),
        'mean_abs_cm': float(np.mean(abs_cm)),
        'p90_abs_cm': float(np.percentile(abs_cm, 90)),
        'median_rel_pct': float(np.median(rel_pct)),
        'mean_rel_pct': float(np.mean(rel_pct)),
        'within_5pct_count': int((rel_pct <= 5.0).sum()),
        'within_5pct_fraction': float((rel_pct <= 5.0).mean()),
        'within_5cm_count': int((abs_cm <= 5.0).sum()),
        'within_5cm_fraction': float((abs_cm <= 5.0).mean()),
    }


def dist_stats(values):
    if len(values) == 0:
        return {'count': 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        'count': int(arr.size),
        'min': float(np.min(arr)),
        'p10': float(np.percentile(arr, 10)),
        'median': float(np.median(arr)),
        'mean': float(np.mean(arr)),
        'p90': float(np.percentile(arr, 90)),
        'max': float(np.max(arr)),
    }


def analyze_reference_visibility(
    ids, i, ref_depths, intrinsics, poses, scale, img_res, tol_m=0.05, min_parallax_deg=2.0
):
    from datasets.mono_plane import camera_z_rays

    h, w = img_res
    n_pts = len(ids)
    n_views = len(ref_depths)
    z_ref_i_m = ref_depths[i].ravel()[ids].astype(np.float64)
    rays = camera_z_rays(ids, w, intrinsics[i], poses[i]).astype(np.float64)
    from_source = rays * (z_ref_i_m[:, None] / scale)
    centers = poses[:, :3, 3].astype(np.float64)
    rotations = poses[:, :3, :3].astype(np.float64)
    world_pts = centers[i] + from_source

    other_views = [j for j in range(n_views) if j != i]
    pair_cat = np.zeros((n_pts, len(other_views)), dtype=np.int32)
    # Categories:
    # 0: out_of_view
    # 1: low_parallax
    # 2: missing_ref_unknown
    # 3: supported
    # 4: occluded
    # 5: depth_inconsistent_far
    pair_cat_nearest = np.zeros_like(pair_cat)
    pair_cat_fullbounds = np.zeros_like(pair_cat)
    cos_gt_90 = np.zeros_like(pair_cat, dtype=bool)
    supported_target_ref_m = np.full((n_pts, len(other_views)), np.nan, dtype=np.float64)
    supported_proj_m = np.full((n_pts, len(other_views)), np.nan, dtype=np.float64)
    supported_px = np.full((n_pts, len(other_views)), np.nan, dtype=np.float64)
    supported_py = np.full((n_pts, len(other_views)), np.nan, dtype=np.float64)

    for col, j in enumerate(other_views):
        from_target = world_pts - centers[j]
        in_target = from_target @ rotations[j]
        z_proj_m = in_target[:, 2] * scale
        proj = in_target @ intrinsics[j][:3, :3].astype(np.float64).T
        z_safe = np.where(in_target[:, 2] > EPS, proj[:, 2], 1.0)
        px = proj[:, 0] / z_safe
        py = proj[:, 1] / z_safe

        denom = np.maximum(np.linalg.norm(from_source, axis=1) * np.linalg.norm(from_target, axis=1), EPS)
        cos_ang = (from_source * from_target).sum(axis=1) / denom
        angle_deg = np.rad2deg(np.arccos(np.clip(cos_ang, -1.0, 1.0)))

        in_bounds_bi = (in_target[:, 2] > EPS) & (px >= 0.0) & (py >= 0.0) & (px < w - 1) & (py < h - 1)
        in_bounds_full = (in_target[:, 2] > EPS) & (px >= -0.5) & (py >= -0.5) & (px < w - 0.5) & (py < h - 0.5)

        cos_gt_90[:, col] = in_bounds_bi & (cos_ang < 0.0)

        # Primary lookup: continuous bilinear if all 4 neighbors valid & ptp <= 0.05m, else nearest valid/0
        z_tgt_m = np.zeros(n_pts, dtype=np.float64)
        z_tgt_nearest_m = np.zeros(n_pts, dtype=np.float64)

        idx_bi = np.flatnonzero(in_bounds_bi)
        if idx_bi.size:
            px_b, py_b = px[idx_bi], py[idx_bi]
            x0 = px_b.astype(np.intp)
            y0 = py_b.astype(np.intp)
            patch = np.stack([
                ref_depths[j][y0, x0],
                ref_depths[j][y0, x0 + 1],
                ref_depths[j][y0 + 1, x0],
                ref_depths[j][y0 + 1, x0 + 1],
            ]).astype(np.float64)
            all_valid = (patch > 0.0).all(axis=0) & np.isfinite(patch).all(axis=0)
            cont = np.ptp(patch, axis=0) <= tol_m
            dx, dy = px_b - x0, py_b - y0
            z_bi = (
                patch[0] * (1.0 - dx) * (1.0 - dy)
                + patch[1] * dx * (1.0 - dy)
                + patch[2] * (1.0 - dx) * dy
                + patch[3] * dx * dy
            )
            xn = np.clip(np.rint(px_b).astype(np.intp), 0, w - 1)
            yn = np.clip(np.rint(py_b).astype(np.intp), 0, h - 1)
            z_nn = ref_depths[j][yn, xn].astype(np.float64)
            z_tgt_nearest_m[idx_bi] = np.where(np.isfinite(z_nn) & (z_nn > 0.0), z_nn, 0.0)
            z_tgt_m[idx_bi] = np.where(all_valid & cont, z_bi, z_tgt_nearest_m[idx_bi])

        def classify(in_b, z_vals):
            cat = np.zeros(n_pts, dtype=np.int32)
            low_p = in_b & (angle_deg < min_parallax_deg)
            cat[low_p] = 1
            geom_ok = in_b & (angle_deg >= min_parallax_deg)
            has_ref = geom_ok & (z_vals > 0.0)
            cat[geom_ok & ~has_ref] = 2
            diff = z_vals - z_proj_m
            sup = has_ref & (np.abs(diff) <= tol_m)
            occ = has_ref & (diff < -tol_m)
            far = has_ref & (diff > tol_m)
            cat[sup] = 3
            cat[occ] = 4
            cat[far] = 5
            return cat

        pair_cat[:, col] = classify(in_bounds_bi, z_tgt_m)
        pair_cat_nearest[:, col] = classify(in_bounds_bi, z_tgt_nearest_m)

        # Full bounds sensitivity check
        z_tgt_full_m = np.zeros(n_pts, dtype=np.float64)
        idx_full = np.flatnonzero(in_bounds_full)
        if idx_full.size:
            xn = np.clip(np.rint(px[idx_full]).astype(np.intp), 0, w - 1)
            yn = np.clip(np.rint(py[idx_full]).astype(np.intp), 0, h - 1)
            z_nn = ref_depths[j][yn, xn].astype(np.float64)
            z_tgt_full_m[idx_full] = np.where(np.isfinite(z_nn) & (z_nn > 0.0), z_nn, 0.0)
        pair_cat_fullbounds[:, col] = classify(in_bounds_full, z_tgt_full_m)

        sup_mask = pair_cat[:, col] == 3
        supported_target_ref_m[sup_mask, col] = z_tgt_m[sup_mask]
        supported_proj_m[sup_mask, col] = z_proj_m[sup_mask]
        supported_px[sup_mask, col] = px[sup_mask]
        supported_py[sup_mask, col] = py[sup_mask]

    sup_counts = (pair_cat == 3).sum(axis=1)
    has_sup = sup_counts >= 1
    has_unknown = (pair_cat == 2).any(axis=1)
    has_occ = (pair_cat == 4).any(axis=1)
    has_far = (pair_cat == 5).any(axis=1)
    has_lowp = (pair_cat == 1).any(axis=1)

    # Pixel-level mutually exclusive summary partition:
    # 0: supported (>=1 other view supports within 5cm)
    # 1: unknown_missing_ref (0 support, >=1 in-bounds >=2deg view missing ref depth)
    # 2: occluded_no_unknown (0 support, 0 unknown, >=1 occluded)
    # 3: far_inconsistent_no_unknown (0 support, 0 unknown, 0 occluded, >=1 far-inconsistent)
    # 4: low_parallax_only (0 support/unknown/occ/far, >=1 <2 deg)
    # 5: all_out_of_view (all 17 views out of view)
    pixel_status = np.full(n_pts, 5, dtype=np.int32)
    pixel_status[has_lowp] = 4
    pixel_status[has_far] = 3
    pixel_status[has_occ] = 2
    pixel_status[has_unknown] = 1
    pixel_status[has_sup] = 0

    other_floor_cols = [col for col, j in enumerate(other_views) if j in FLOOR_VIEWS]
    non_floor_cols = [col for col, j in enumerate(other_views) if j not in FLOOR_VIEWS]

    per_target_view = {}
    for col, j in enumerate(other_views):
        c = pair_cat[:, col]
        per_target_view[str(j)] = {
            'out_of_view': int((c == 0).sum()),
            'low_parallax': int((c == 1).sum()),
            'missing_ref_unknown': int((c == 2).sum()),
            'supported': int((c == 3).sum()),
            'occluded': int((c == 4).sum()),
            'depth_inconsistent_far': int((c == 5).sum()),
        }

    return {
        'other_views': other_views,
        'pair_cat': pair_cat,
        'pair_cat_nearest': pair_cat_nearest,
        'pair_cat_fullbounds': pair_cat_fullbounds,
        'supported_target_ref_m': supported_target_ref_m,
        'supported_proj_m': supported_proj_m,
        'supported_px': supported_px,
        'supported_py': supported_py,
        'sup_counts': sup_counts,
        'pixel_status': pixel_status,
        'stats': {
            'valid_ref_pixels': int(n_pts),
            'supported_ge1': int(has_sup.sum()),
            'supported_ge1_fraction': float(has_sup.mean()) if n_pts else 0.0,
            'supported_ge2': int((sup_counts >= 2).sum()),
            'supported_ge3': int((sup_counts >= 3).sum()),
            'supported_by_annotated_floor_views_ge1': int((pair_cat[:, other_floor_cols] == 3).any(axis=1).sum()),
            'supported_by_non_floor_views_ge1': int((pair_cat[:, non_floor_cols] == 3).any(axis=1).sum()),
            'supported_ge1_nearest_sensitivity': int((pair_cat_nearest == 3).any(axis=1).sum()),
            'supported_ge1_fullbounds_sensitivity': int((pair_cat_fullbounds == 3).any(axis=1).sum()),
            'pixel_partition': {
                'supported': int((pixel_status == 0).sum()),
                'unknown_missing_ref': int((pixel_status == 1).sum()),
                'occluded_no_unknown': int((pixel_status == 2).sum()),
                'far_inconsistent_no_unknown': int((pixel_status == 3).sum()),
                'low_parallax_only': int((pixel_status == 4).sum()),
                'all_out_of_view': int((pixel_status == 5).sum()),
            },
            'pixel_nonexclusive_presence': {
                'any_out_of_view': int((pair_cat == 0).any(axis=1).sum()),
                'any_low_parallax': int((pair_cat == 1).any(axis=1).sum()),
                'any_missing_ref_unknown': int(has_unknown.sum()),
                'any_supported': int(has_sup.sum()),
                'any_occluded': int(has_occ.sum()),
                'any_depth_inconsistent_far': int(has_far.sum()),
                'any_cos_gt_90_deg': int(cos_gt_90.any(axis=1).sum()),
            },
            'pair_totals_17_neighbors': {
                'total_pairs': int(pair_cat.size),
                'out_of_view': int((pair_cat == 0).sum()),
                'low_parallax': int((pair_cat == 1).sum()),
                'missing_ref_unknown': int((pair_cat == 2).sum()),
                'supported': int((pair_cat == 3).sum()),
                'occluded': int((pair_cat == 4).sum()),
                'depth_inconsistent_far': int((pair_cat == 5).sum()),
            },
            'per_target_view': per_target_view,
        },
    }


def analyze_mono_funnel(
    ids, i, mono_depths, mono_valid, certainty, intrinsics, poses, scale, img_res,
    rel_tol=0.05, min_parallax_deg=2.0, round_trip_px=2.0, cert_thresh=0.5
):
    h, w = img_res
    n_pts = len(ids)
    n_views = len(mono_depths)
    other_views = [j for j in range(n_views) if j != i]

    depths = [np.asarray(d, dtype=np.float32).reshape(h, w) for d in mono_depths]
    valid = [
        (np.asarray(v, dtype=bool).reshape(h, w) & np.isfinite(d) & (d > EPS))
        for d, v in zip(depths, mono_valid)
    ]
    intrinsics = np.asarray(intrinsics, dtype=np.float32)[:, :3, :3]
    inv_intrinsics = np.linalg.inv(intrinsics)
    poses = np.asarray(poses, dtype=np.float32)
    rotations, centers = poses[:, :3, :3], poses[:, :3, 3]
    cos_limit = np.float32(np.cos(np.deg2rad(min_parallax_deg)))

    cert_i = np.asarray(certainty[i], dtype=np.float32).ravel()[ids]
    src_valid = valid[i].ravel()[ids]
    low_cert = cert_i < cert_thresh
    p0 = src_valid & low_cert

    y, x = np.divmod(ids, w)
    uv = np.column_stack((x, y, np.ones_like(x))).astype(np.float32)
    z_src = depths[i].ravel()[ids]
    local_pts = (uv @ inv_intrinsics[i].T) * z_src[:, None]
    from_source = local_pts @ rotations[i].T
    world_pts = from_source + centers[i]

    pass_c1 = np.zeros((n_pts, len(other_views)), dtype=bool)
    pass_c2 = np.zeros((n_pts, len(other_views)), dtype=bool)
    pass_c3 = np.zeros((n_pts, len(other_views)), dtype=bool)
    pass_c4 = np.zeros((n_pts, len(other_views)), dtype=bool)
    fail_code = np.zeros((n_pts, len(other_views)), dtype=np.int32)
    # fail_code on P0 pairs:
    # 1: behind / out of bounds
    # 2: cos_angle < 0 (>90 deg)
    # 3: low parallax (<2 deg)
    # 4: target view mono completely disabled (e.g., view 12)
    # 5: target 2x2 has invalid mono pixel (view enabled)
    # 6: target 2x2 local depth jump (ptp > 5% z_proj)
    # 7: cross-view mono depth diff > 5%
    # 8: round-trip back_z <= 0 or > 2.0 px
    # 9: pass all (verified)

    c2_rel_diffs = []
    c2_signed_cm_diffs = []
    c3_round_trip_errs = []

    pair_details = {
        'rel_diff': np.full((n_pts, len(other_views)), np.nan, dtype=np.float64),
        'signed_cm_diff': np.full((n_pts, len(other_views)), np.nan, dtype=np.float64),
        'round_trip_px': np.full((n_pts, len(other_views)), np.nan, dtype=np.float64),
        'z_other_m': np.full((n_pts, len(other_views)), np.nan, dtype=np.float64),
        'z_proj_m': np.full((n_pts, len(other_views)), np.nan, dtype=np.float64),
    }

    for col, j in enumerate(other_views):
        from_target = world_pts - centers[j]
        in_target = from_target @ rotations[j]
        denom = np.maximum(np.linalg.norm(from_source, axis=1) * np.linalg.norm(from_target, axis=1), np.float32(EPS))
        cos_angle = (from_source * from_target).sum(axis=1) / denom

        projected = in_target @ intrinsics[j].T
        z_safe = np.where(in_target[:, 2] > EPS, projected[:, 2], np.float32(1.0))
        px = projected[:, 0] / z_safe
        py = projected[:, 1] / z_safe

        in_front_bounds = (in_target[:, 2] > EPS) & (px >= 0) & (py >= 0) & (px < w - 1) & (py < h - 1)
        angle_ok = (cos_angle >= 0) & (cos_angle <= cos_limit)
        c1 = p0 & in_front_bounds & angle_ok
        pass_c1[:, col] = c1

        # Record stage 1 sub-failures for P0
        fail_code[p0 & ~in_front_bounds, col] = 1
        fail_code[p0 & in_front_bounds & (cos_angle < 0), col] = 2
        fail_code[p0 & in_front_bounds & (cos_angle >= 0) & (cos_angle > cos_limit), col] = 3

        idx1 = np.flatnonzero(c1)
        if not idx1.size:
            continue

        if not valid[j].any():
            fail_code[idx1, col] = 4
            continue

        px1, py1 = px[idx1], py[idx1]
        x0, y0 = px1.astype(np.intp), py1.astype(np.intp)
        xs, ys = (x0, x0 + 1, x0, x0 + 1), (y0, y0, y0 + 1, y0 + 1)
        patch = np.stack([depths[j][yi, xi] for xi, yi in zip(xs, ys)])
        all_valid = np.logical_and.reduce([valid[j][yi, xi] for xi, yi in zip(xs, ys)])
        z_proj = in_target[idx1, 2]
        neighbors_agree = np.ptp(patch, axis=0) <= rel_tol * z_proj
        dx, dy = px1 - x0, py1 - y0
        z_other = (
            patch[0] * (1.0 - dx) * (1.0 - dy)
            + patch[1] * dx * (1.0 - dy)
            + patch[2] * (1.0 - dx) * dy
            + patch[3] * dx * dy
        )

        c2_local = all_valid & neighbors_agree
        pass_c2[idx1[c2_local], col] = True

        fail_code[idx1[~all_valid], col] = 5
        fail_code[idx1[all_valid & ~neighbors_agree], col] = 6

        idx2 = idx1[c2_local]
        if not idx2.size:
            continue

        z_other_2 = z_other[c2_local]
        z_proj_2 = z_proj[c2_local]
        rel_diff_2 = np.abs(z_other_2 - z_proj_2) / z_proj_2
        signed_cm_2 = (z_other_2 - z_proj_2) * scale * 100.0
        c2_rel_diffs.append(rel_diff_2)
        c2_signed_cm_diffs.append(signed_cm_2)

        pair_details['rel_diff'][idx2, col] = rel_diff_2
        pair_details['signed_cm_diff'][idx2, col] = signed_cm_2
        pair_details['z_other_m'][idx2, col] = z_other_2 * scale
        pair_details['z_proj_m'][idx2, col] = z_proj_2 * scale

        c3_local = rel_diff_2 <= rel_tol
        pass_c3[idx2[c3_local], col] = True
        fail_code[idx2[~c3_local], col] = 7

        idx3 = idx2[c3_local]
        if not idx3.size:
            continue

        other_uv = np.column_stack((px[idx3], py[idx3], np.ones(idx3.size, np.float32)))
        other_point = (other_uv @ inv_intrinsics[j].T) * z_other_2[c3_local, None]
        back = (other_point @ rotations[j].T + centers[j] - centers[i]) @ rotations[i]
        back_projected = back @ intrinsics[i].T
        back_uv = back_projected[:, :2] / np.maximum(back_projected[:, 2:3], np.float32(EPS))
        rt_err = np.linalg.norm(back_uv - uv[idx3, :2], axis=1)
        c3_round_trip_errs.append(rt_err)
        pair_details['round_trip_px'][idx3, col] = rt_err

        c4_local = (back[:, 2] > EPS) & (rt_err <= round_trip_px)
        pass_c4[idx3[c4_local], col] = True
        fail_code[idx3[~c4_local], col] = 8
        fail_code[idx3[c4_local], col] = 9

    p1 = p0 & pass_c1.any(axis=1)
    p2 = p0 & pass_c2.any(axis=1)
    p3 = p0 & pass_c3.any(axis=1)
    p4 = p0 & pass_c4.any(axis=1)

    # Pixel-level cumulative stop stage:
    # 0: Verified (passed P4)
    # 1: Not candidate: cert >= 0.5 (with valid src mono)
    # 2: Not candidate: src mono invalid
    # 3: Fail S1: out of view or low parallax in all 17 neighbors
    # 4: Fail S2: target mono invalid or local jump (>5% ptp)
    # 5: Fail S3: cross-view mono depth diff > 5%
    # 6: Fail S4: round-trip reprojection > 2 px
    stop_stage = np.zeros(n_pts, dtype=np.int32)
    stop_stage[~src_valid] = 2
    stop_stage[src_valid & ~low_cert] = 1
    stop_stage[p0 & ~p1] = 3
    stop_stage[p1 & ~p2] = 4
    stop_stage[p2 & ~p3] = 5
    stop_stage[p3 & ~p4] = 6
    stop_stage[p4] = 0

    return {
        'other_views': other_views,
        'src_valid': src_valid,
        'low_cert': low_cert,
        'p0': p0,
        'p1': p1,
        'p2': p2,
        'p3': p3,
        'p4': p4,
        'stop_stage': stop_stage,
        'pass_c1': pass_c1,
        'pass_c2': pass_c2,
        'pass_c3': pass_c3,
        'pass_c4': pass_c4,
        'fail_code': fail_code,
        'pair_details': pair_details,
        'c2_rel_diffs': np.concatenate(c2_rel_diffs) if c2_rel_diffs else np.array([], dtype=np.float64),
        'c2_signed_cm_diffs': np.concatenate(c2_signed_cm_diffs) if c2_signed_cm_diffs else np.array([], dtype=np.float64),
        'c3_round_trip_errs': np.concatenate(c3_round_trip_errs) if c3_round_trip_errs else np.array([], dtype=np.float64),
    }


def summarize_funnel_subset(mono_res, subset_mask=None):
    if subset_mask is None:
        subset_mask = np.ones_like(mono_res['p0'], dtype=bool)
    n_total = int(subset_mask.sum())
    p0 = mono_res['p0'] & subset_mask
    p1 = mono_res['p1'] & subset_mask
    p2 = mono_res['p2'] & subset_mask
    p3 = mono_res['p3'] & subset_mask
    p4 = mono_res['p4'] & subset_mask
    src_valid = mono_res['src_valid'] & subset_mask
    low_cert = mono_res['low_cert'] & subset_mask
    return {
        'total_pixels': n_total,
        'src_mono_valid': int(src_valid.sum()),
        'src_low_cert': int(low_cert.sum()),
        'p0_initial_candidates': int(p0.sum()),
        'p1_after_bounds_and_parallax': int(p1.sum()),
        'p2_after_target_valid_and_smooth': int(p2.sum()),
        'p3_after_depth_diff_5pct': int(p3.sum()),
        'p4_after_round_trip_2px_verified': int(p4.sum()),
        'eliminated_by_stage': {
            'not_candidate_cert_ge_0_5_or_invalid_src': int(n_total - p0.sum()),
            'not_candidate_invalid_src_only': int((subset_mask & ~mono_res['src_valid']).sum()),
            'not_candidate_cert_ge_0_5_with_valid_src': int((subset_mask & mono_res['src_valid'] & ~mono_res['low_cert']).sum()),
            's1_out_of_view_or_low_parallax': int((p0 & ~p1).sum()),
            's2_target_mono_invalid_or_jump': int((p1 & ~p2).sum()),
            's3_depth_diff_gt_5pct': int((p2 & ~p3).sum()),
            's4_round_trip_gt_2px': int((p3 & ~p4).sum()),
        },
    }


def summarize_ref_supported_pairs(ref_res, mono_res, ref_depths, mono_depths, scale, img_res):
    # Inspect the exact (pixel, neighbor) pairs that reference depth marked as supported (cat == 3)
    sup_pairs = ref_res['pair_cat'] == 3
    n_sup_pairs = int(sup_pairs.sum())
    if n_sup_pairs == 0:
        return {'total_ref_supported_pairs': 0}

    code_names = {
        0: 'not_p0_candidate',
        1: 's1_mono_behind_or_out_of_bounds',
        2: 's1_mono_cos_lt_0',
        3: 's1_mono_low_parallax',
        4: 's2_target_view_mono_disabled',
        5: 's2_target_2x2_invalid',
        6: 's2_target_2x2_depth_jump',
        7: 's3_mono_depth_diff_gt_5pct',
        8: 's4_mono_round_trip_gt_2px',
        9: 'passed_all',
    }
    codes = mono_res['fail_code'][sup_pairs]
    code_counts = {name: int((codes == k).sum()) for k, name in code_names.items() if (codes == k).any()}

    other_views = ref_res['other_views']
    view_breakdown = {}
    for col, j in enumerate(other_views):
        m = sup_pairs[:, col]
        if not m.any():
            continue
        c = mono_res['fail_code'][m, col]
        # Also evaluate target view's aligned mono depth vs target reference depth at projected (px, py)
        tgt_mono_m = np.nan
        tgt_ref_m = ref_res['supported_target_ref_m'][m, col]
        px = ref_res['supported_px'][m, col]
        py = ref_res['supported_py'][m, col]
        h, w = img_res
        xn = np.clip(np.rint(px).astype(np.intp), 0, w - 1)
        yn = np.clip(np.rint(py).astype(np.intp), 0, h - 1)
        tgt_mono_arr = mono_depths[j].reshape(h, w)[yn, xn] * scale
        tgt_err_cm = (tgt_mono_arr - tgt_ref_m) * 100.0
        tgt_valid = tgt_mono_arr > 0
        view_breakdown[str(j)] = {
            'ref_supported_pairs': int(m.sum()),
            'mono_pair_outcomes': {name: int((c == k).sum()) for k, name in code_names.items() if (c == k).any()},
            'target_mono_vs_target_ref_cm': {
                'valid_count': int(tgt_valid.sum()),
                'median_signed_cm': float(np.median(tgt_err_cm[tgt_valid])) if tgt_valid.any() else None,
                'median_abs_cm': float(np.median(np.abs(tgt_err_cm[tgt_valid]))) if tgt_valid.any() else None,
            },
        }

    rel_vals = mono_res['pair_details']['rel_diff'][sup_pairs]
    rel_vals = rel_vals[np.isfinite(rel_vals)]
    signed_cm_vals = mono_res['pair_details']['signed_cm_diff'][sup_pairs]
    signed_cm_vals = signed_cm_vals[np.isfinite(signed_cm_vals)]
    rt_vals = mono_res['pair_details']['round_trip_px'][sup_pairs]
    rt_vals = rt_vals[np.isfinite(rt_vals)]

    return {
        'total_ref_supported_pairs': n_sup_pairs,
        'mono_pair_outcomes': code_counts,
        'c2_mono_rel_diff_on_ref_supported_pairs': dist_stats(rel_vals),
        'c2_mono_signed_cm_diff_on_ref_supported_pairs': dist_stats(signed_cm_vals),
        'c3_round_trip_px_on_ref_supported_pairs': dist_stats(rt_vals),
        'by_target_view': view_breakdown,
    }


def plot_diagnosis(output_path, data_aligned, regions, per_view_data):
    h, w = data_aligned.img_res
    fig, axes = plt.subplots(len(FLOOR_VIEWS), 4, figsize=(17.5, 11.5), layout='constrained')

    ref_cmap = ListedColormap(['#2A9D69', '#E9B949', '#D1495B', '#4B5563'])
    ref_norm = BoundaryNorm(np.arange(-0.5, 4.5), 4)
    # Ref plot category:
    # 0: Supported (>=1 view)
    # 1: Unknown (missing target ref)
    # 2: Occluded (no unknown)
    # 3: Out of view / <2 deg / Far-inconsistent (no unknown/occluded)

    stop_cmap = ListedColormap(['#2A9D69', '#9CA3AF', '#6B7280', '#3B82F6', '#8B5CF6', '#EA580C', '#DC2626'])
    stop_norm = BoundaryNorm(np.arange(-0.5, 7.5), 7)
    # Stop stage:
    # 0: Verified
    # 1: Not candidate (cert >= 0.5)
    # 2: Not candidate (src mono invalid)
    # 3: Fail S1 (out of view / <2 deg)
    # 4: Fail S2 (tgt mono invalid / jump)
    # 5: Fail S3 (depth diff > 5%)
    # 6: Fail S4 (round-trip > 2 px)

    all_bias = np.concatenate([
        d['bias_cm'][d['src_valid']] for d in per_view_data.values() if d['src_valid'].any()
    ])
    vlim = max(20.0, float(np.ceil(np.percentile(np.abs(all_bias), 98) / 5.0) * 5.0)) if all_bias.size else 50.0

    last_bias_sc = None
    for row, view in enumerate(FLOOR_VIEWS):
        vd = per_view_data[view]
        ids = vd['ids']
        y, x = np.divmod(ids, w)
        roi_mask = regions[view].reshape(h, w)
        ry, rx = np.nonzero(roi_mask)
        y0, y1 = max(0, int(ry.min()) - 10), min(h, int(ry.max()) + 11)
        x0, x1 = max(0, int(rx.min()) - 10), min(w, int(rx.max()) + 11)

        rgb_full = data_aligned.rgb_images[view].numpy().reshape(h, w, 3).clip(0.0, 1.0)
        rgb_crop = rgb_full[y0:y1, x0:x1]
        poly = np.asarray(vd['polygon'], dtype=np.float64)
        poly_closed = np.vstack([poly, poly[0]])

        # Col 1: Full RGB + polygon + valid vs missing ref inside polygon
        ax0 = axes[row, 0]
        ax0.imshow(rgb_full)
        ax0.plot(poly_closed[:, 0], poly_closed[:, 1], color='#FDE047', linewidth=1.6)
        grid_missing = vd['missing_ref_ids']
        if grid_missing.size:
            my, mx = np.divmod(grid_missing, w)
            ax0.scatter(mx, my, c='#9CA3AF', s=4.0, alpha=0.6, linewidths=0)
        ax0.scatter(x, y, c='#22C55E', s=4.0, alpha=0.85, linewidths=0)
        ax0.set_title(
            f'View {view:02d}: Floor ROI ({len(ids)} valid ref, {len(grid_missing)} zero-ref)',
            fontsize=9.5,
        )

        # Col 2: Reference visibility
        ax1 = axes[row, 1]
        ax1.imshow(rgb_crop, alpha=0.45)
        ax1.plot(poly_closed[:, 0] - x0, poly_closed[:, 1] - y0, color='#111827', linewidth=1.1, linestyle='--')
        ps = vd['ref_pixel_status']
        ref_cat = np.where(ps == 0, 0, np.where(ps == 1, 1, np.where(ps == 2, 2, 3)))
        ax1.scatter(x - x0, y - y0, c=ref_cat, cmap=ref_cmap, norm=ref_norm, s=9.0, linewidths=0)
        n_sup = int((ps == 0).sum())
        n_unk = int((ps == 1).sum())
        ax1.set_title(
            f'Ref depth visibility: {n_sup}/{len(ids)} supported ({n_sup / len(ids):.1%}), {n_unk} unknown',
            fontsize=9.5,
        )

        # Col 3: Mono funnel stop stage
        ax2 = axes[row, 2]
        ax2.imshow(rgb_crop, alpha=0.45)
        ax2.plot(poly_closed[:, 0] - x0, poly_closed[:, 1] - y0, color='#111827', linewidth=1.1, linestyle='--')
        st = vd['stop_stage']
        sup_mask = ps == 0
        if (~sup_mask).any():
            ax2.scatter(
                x[~sup_mask] - x0, y[~sup_mask] - y0,
                c=st[~sup_mask], cmap=stop_cmap, norm=stop_norm, s=8.0, alpha=0.75, linewidths=0,
            )
        if sup_mask.any():
            ax2.scatter(
                x[sup_mask] - x0, y[sup_mask] - y0,
                c=st[sup_mask], cmap=stop_cmap, norm=stop_norm, s=14.0,
                edgecolors='#000000', linewidths=0.45,
            )
        ax2.set_title(
            f'Mono verification: {int((st == 0).sum())}/{len(ids)} passed (black edge = ref supported)',
            fontsize=9.5,
        )

        # Col 4: Source aligned mono vs ref depth signed error (cm)
        ax3 = axes[row, 3]
        ax3.imshow(rgb_crop, alpha=0.35)
        ax3.plot(poly_closed[:, 0] - x0, poly_closed[:, 1] - y0, color='#111827', linewidth=1.1, linestyle='--')
        sv = vd['src_valid']
        if (~sv).any():
            ax3.scatter(x[~sv] - x0, y[~sv] - y0, c='#374151', s=9.0, marker='x', linewidths=0.8)
        if sv.any():
            last_bias_sc = ax3.scatter(
                x[sv] - x0, y[sv] - y0, c=vd['bias_cm'][sv], cmap='coolwarm',
                vmin=-vlim, vmax=vlim, s=9.5, linewidths=0,
            )
        med_s = vd['src_bias_stats']['median_signed_cm']
        med_r = vd['src_bias_stats']['median_rel_pct']
        ax3.set_title(
            f'Src aligned mono - ref: med {med_s:+.1f} cm ({med_r:.1f}% rel)',
            fontsize=9.5,
        )

    for ax in axes.flat:
        ax.set_axis_off()

    # Legends across top/bottom
    ref_handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2A9D69', markersize=6, label='Ref: Supported (>=1 view, <=5cm)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#E9B949', markersize=6, label='Ref: Unknown (target ref=0)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#D1495B', markersize=6, label='Ref: Occluded'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#4B5563', markersize=6, label='Ref: Out/LowParallax/Far'),
    ]
    stop_handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2A9D69', markersize=6, label='Mono: Passed'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#9CA3AF', markersize=6, label='Skip: cert>=0.5'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#6B7280', markersize=6, label='Skip: src mono invalid'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3B82F6', markersize=6, label='Fail S1: Out/<2 deg'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#8B5CF6', markersize=6, label='Fail S2: Tgt invalid/jump'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#EA580C', markersize=6, label='Fail S3: Depth diff>5%'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#DC2626', markersize=6, label='Fail S4: Round-trip>2px'),
    ]
    fig.legend(handles=ref_handles, loc='lower left', bbox_to_anchor=(0.02, 0.005), ncol=2, fontsize=8, frameon=True)
    fig.legend(handles=stop_handles, loc='lower center', bbox_to_anchor=(0.56, 0.005), ncol=3, fontsize=8, frameon=True)
    if last_bias_sc is not None:
        fig.colorbar(last_bias_sc, ax=axes[:, 3].tolist(), shrink=0.65, pad=0.02, label='Aligned mono - ref (cm)')

    fig.suptitle(
        'ScanNet scan710 exposed_floor Diagnosis: Reference Multi-View Support vs. Monocular Verification Funnel',
        fontsize=12.5,
    )
    fig.savefig(output_path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def main():
    args = parse_args()
    exp_root = args.experiment.resolve()
    out_root = args.output.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(CODE_DIR))
    os.chdir(CODE_DIR)

    from datasets import mono_align
    from datasets.mono_plane import load_regions

    conf, data_aligned, data_verified = load_verified_dataset(exp_root)
    scene_dir = Path(data_aligned.instance_dir).resolve()
    n_images = len(data_aligned)
    h, w = data_aligned.img_res

    manifest_info = verify_manifest_and_scales(exp_root, scene_dir, n_images)
    scale = manifest_info['scene_scale_m_per_unit']

    regions_spec = json.loads((exp_root / 'plane_regions.json').read_text(encoding='utf-8-sig'))
    floor_polygons = {
        int(k): v for item in regions_spec['regions'] if item['name'] == 'exposed_floor'
        for k, v in item['polygons'].items()
    }
    regions = load_regions(str(exp_root / 'plane_regions.json'), 710, (h, w), n_images)
    floor_regions = regions['exposed_floor']

    ref_depths = []
    for idx in range(n_images):
        d = np.load(scene_dir / 'depth' / f'{idx:06d}.npy')
        if d.shape != (h, w):
            raise ValueError(f'Reference depth shape mismatch in view {idx}: {d.shape}')
        ref_depths.append(d)

    grid = np.zeros((h, w), dtype=bool)
    grid[2::5, 2::5] = True
    grid_flat = grid.ravel()

    intrinsics = torch.stack(data_aligned.intrinsics_all).numpy()
    poses = torch.stack(data_aligned.pose_all).numpy()
    mono_depths = [d.numpy().reshape(-1) for d in data_aligned.mono_depth_images]
    mono_valid_pre = [v.numpy().reshape(-1) > 0.5 for v in data_aligned.mono_valid_images]
    certainty = [m['certainty'].numpy().reshape(-1) for m in data_aligned.match_dicts]
    mono_valid_post_dataset = [v.numpy().reshape(-1) > 0.5 for v in data_verified.mono_valid_images]

    rel_tol = float(conf['dataset']['mono_verify_rel_tol'])
    min_parallax_deg = float(conf['dataset']['mono_verify_min_parallax_deg'])
    round_trip_px = float(conf['dataset']['mono_verify_round_trip_px'])
    cert_thresh = float(conf['dataset']['mono_verify_cert_thresh'])

    # Also check why image 12 failed alignment if disabled
    aligned_valid_counts = {str(idx): int(v.sum()) for idx, v in enumerate(mono_valid_pre)}
    disabled_views = [idx for idx, v in enumerate(mono_valid_pre) if not v.any()]

    per_view_summary = {}
    per_view_plot = {}
    all_ref_status = []
    all_mono_res = []
    all_ref_m = []
    all_mono_m = []
    all_src_valid = []
    all_ref_sup_and_fail_mask = []
    all_ref_sup_pair_summaries = []

    for view in FLOOR_VIEWS:
        roi = floor_regions[view]
        d_ref_flat = ref_depths[view].ravel()
        valid_ref_flat = np.isfinite(d_ref_flat) & (d_ref_flat > 0.0)
        ids = np.flatnonzero(roi & grid_flat & valid_ref_flat)
        missing_ref_ids = np.flatnonzero(roi & grid_flat & ~valid_ref_flat)

        dense_roi_px = int(roi.sum())
        dense_valid_ref_px = int((roi & valid_ref_flat).sum())
        dense_verified_px = int((roi & mono_valid_post_dataset[view]).sum())

        ref_res = analyze_reference_visibility(
            ids, view, ref_depths, intrinsics, poses, scale, (h, w),
            tol_m=0.05, min_parallax_deg=min_parallax_deg,
        )
        mono_res = analyze_mono_funnel(
            ids, view, mono_depths, mono_valid_pre, certainty, intrinsics, poses, scale, (h, w),
            rel_tol=rel_tol, min_parallax_deg=min_parallax_deg,
            round_trip_px=round_trip_px, cert_thresh=cert_thresh,
        )

        # Mandatory equivalence check against SceneDatasetDN verified output
        ds_verified_ids = mono_valid_post_dataset[view][ids]
        if not np.array_equal(mono_res['p4'], ds_verified_ids):
            raise AssertionError(
                f'View {view}: funnel P4 ({mono_res["p4"].sum()}) != SceneDatasetDN verified ({ds_verified_ids.sum()})'
            )

        z_ref_m = d_ref_flat[ids].astype(np.float64)
        z_mono_m = mono_depths[view][ids].astype(np.float64) * scale
        src_valid = mono_res['src_valid']
        ref_sup = ref_res['pixel_status'] == 0
        ref_sup_fail = ref_sup & ~mono_res['p4']

        all_ref_bias = error_stats(z_mono_m, z_ref_m, src_valid)
        sup_fail_bias = error_stats(z_mono_m, z_ref_m, src_valid & ref_sup_fail)
        pair_sup_summary = summarize_ref_supported_pairs(
            ref_res, mono_res, ref_depths, mono_depths, scale, (h, w)
        )

        per_view_summary[str(view)] = {
            'dense_roi_pixels': dense_roi_px,
            'dense_valid_ref_pixels': dense_valid_ref_px,
            'dense_mono_verified_pixels': dense_verified_px,
            'sampled_grid_roi_pixels': int((roi & grid_flat).sum()),
            'sampled_valid_ref_pixels': int(len(ids)),
            'sampled_zero_ref_pixels': int(len(missing_ref_ids)),
            'reference_visibility': ref_res['stats'],
            'mono_funnel_all_ref_pixels': summarize_funnel_subset(mono_res),
            'mono_funnel_on_ref_supported_pixels': summarize_funnel_subset(mono_res, ref_sup),
            'ref_supported_but_mono_failed_count': int(ref_sup_fail.sum()),
            'ref_supported_pair_mono_outcomes': pair_sup_summary,
            'source_mono_vs_ref_all': all_ref_bias,
            'source_mono_vs_ref_on_ref_supported_failed': sup_fail_bias,
            'c2_mono_rel_diff_distribution': dist_stats(mono_res['c2_rel_diffs']),
            'c2_mono_signed_cm_diff_distribution': dist_stats(mono_res['c2_signed_cm_diffs']),
            'c3_round_trip_px_distribution': dist_stats(mono_res['c3_round_trip_errs']),
        }

        per_view_plot[view] = {
            'ids': ids,
            'missing_ref_ids': missing_ref_ids,
            'polygon': floor_polygons[view],
            'ref_pixel_status': ref_res['pixel_status'],
            'stop_stage': mono_res['stop_stage'],
            'src_valid': src_valid,
            'bias_cm': (z_mono_m - z_ref_m) * 100.0,
            'src_bias_stats': all_ref_bias,
        }

        all_ref_status.append(ref_res['pixel_status'])
        all_mono_res.append(mono_res)
        all_ref_m.append(z_ref_m)
        all_mono_m.append(z_mono_m)
        all_src_valid.append(src_valid)
        all_ref_sup_and_fail_mask.append(ref_sup_fail)
        all_ref_sup_pair_summaries.append(pair_sup_summary)

    # Aggregate totals across views 4, 9, 13
    cat_ref_status = np.concatenate(all_ref_status)
    cat_ref_m = np.concatenate(all_ref_m)
    cat_mono_m = np.concatenate(all_mono_m)
    cat_src_valid = np.concatenate(all_src_valid)
    cat_ref_sup = cat_ref_status == 0
    cat_ref_sup_fail = np.concatenate(all_ref_sup_and_fail_mask)

    total_sampled = int(len(cat_ref_status))
    if total_sampled != 3644:
        raise AssertionError(f'Expected 3,644 sampled reference pixels, got {total_sampled}')

    # Aggregate funnel counts
    def sum_funnel(key):
        keys = [
            'total_pixels', 'src_mono_valid', 'src_low_cert', 'p0_initial_candidates',
            'p1_after_bounds_and_parallax', 'p2_after_target_valid_and_smooth',
            'p3_after_depth_diff_5pct', 'p4_after_round_trip_2px_verified',
        ]
        agg = {k: sum(per_view_summary[str(v)][key][k] for v in FLOOR_VIEWS) for k in keys}
        elim_keys = per_view_summary[str(FLOOR_VIEWS[0])][key]['eliminated_by_stage'].keys()
        agg['eliminated_by_stage'] = {
            ek: sum(per_view_summary[str(v)][key]['eliminated_by_stage'][ek] for v in FLOOR_VIEWS)
            for ek in elim_keys
        }
        return agg

    total_ref_vis = {
        'valid_ref_pixels': total_sampled,
        'supported_ge1': int(cat_ref_sup.sum()),
        'supported_ge1_fraction': float(cat_ref_sup.mean()),
        'supported_ge2': sum(per_view_summary[str(v)]['reference_visibility']['supported_ge2'] for v in FLOOR_VIEWS),
        'supported_ge3': sum(per_view_summary[str(v)]['reference_visibility']['supported_ge3'] for v in FLOOR_VIEWS),
        'supported_by_annotated_floor_views_ge1': sum(
            per_view_summary[str(v)]['reference_visibility']['supported_by_annotated_floor_views_ge1']
            for v in FLOOR_VIEWS
        ),
        'supported_by_non_floor_views_ge1': sum(
            per_view_summary[str(v)]['reference_visibility']['supported_by_non_floor_views_ge1']
            for v in FLOOR_VIEWS
        ),
        'supported_ge1_nearest_sensitivity': sum(
            per_view_summary[str(v)]['reference_visibility']['supported_ge1_nearest_sensitivity']
            for v in FLOOR_VIEWS
        ),
        'supported_ge1_fullbounds_sensitivity': sum(
            per_view_summary[str(v)]['reference_visibility']['supported_ge1_fullbounds_sensitivity']
            for v in FLOOR_VIEWS
        ),
        'pixel_partition': {
            k: sum(per_view_summary[str(v)]['reference_visibility']['pixel_partition'][k] for v in FLOOR_VIEWS)
            for k in per_view_summary[str(FLOOR_VIEWS[0])]['reference_visibility']['pixel_partition']
        },
        'pixel_nonexclusive_presence': {
            k: sum(
                per_view_summary[str(v)]['reference_visibility']['pixel_nonexclusive_presence'][k]
                for v in FLOOR_VIEWS
            )
            for k in per_view_summary[str(FLOOR_VIEWS[0])]['reference_visibility']['pixel_nonexclusive_presence']
        },
    }

    summary = {
        'experiment_dir': str(exp_root),
        'scene_dir': str(scene_dir),
        'floor_views': list(FLOOR_VIEWS),
        'manifest_and_scale': manifest_info,
        'verification_params': {
            'mono_verify_cert_thresh': cert_thresh,
            'mono_verify_rel_tol': rel_tol,
            'mono_verify_min_parallax_deg': min_parallax_deg,
            'mono_verify_round_trip_px': round_trip_px,
            'ref_support_tol_m': 0.05,
        },
        'dataset_alignment': {
            'mono_type': data_aligned.mono_type,
            'disabled_views': disabled_views,
            'aligned_valid_counts': aligned_valid_counts,
            'mono_stats_per_view': data_aligned.mono_stats,
        },
        'totals': {
            'dense_roi_pixels': sum(per_view_summary[str(v)]['dense_roi_pixels'] for v in FLOOR_VIEWS),
            'dense_valid_ref_pixels': sum(per_view_summary[str(v)]['dense_valid_ref_pixels'] for v in FLOOR_VIEWS),
            'dense_mono_verified_pixels': sum(per_view_summary[str(v)]['dense_mono_verified_pixels'] for v in FLOOR_VIEWS),
            'sampled_valid_ref_pixels': total_sampled,
            'reproduced_3644_reference_pixels': total_sampled == 3644,
            'reference_visibility': total_ref_vis,
            'mono_funnel_all_ref_pixels': sum_funnel('mono_funnel_all_ref_pixels'),
            'mono_funnel_on_ref_supported_pixels': sum_funnel('mono_funnel_on_ref_supported_pixels'),
            'ref_supported_but_mono_failed_count': int(cat_ref_sup_fail.sum()),
            'source_mono_vs_ref_all': error_stats(cat_mono_m, cat_ref_m, cat_src_valid),
            'source_mono_vs_ref_on_ref_supported_failed': error_stats(
                cat_mono_m, cat_ref_m, cat_src_valid & cat_ref_sup_fail
            ),
        },
        'per_view': per_view_summary,
        'rerun_command': 'D:\\learn\\conda\\miniforge3\\envs\\sparis\\python.exe code\\tools\\diagnose_scan710_floor.py',
    }

    (out_root / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    plot_diagnosis(out_root / 'floor_diagnosis.png', data_aligned, floor_regions, per_view_plot)
    print(json.dumps({
        'output_dir': str(out_root),
        'manifest_all_matched': manifest_info['manifest_all_matched'],
        'sampled_valid_ref_pixels': total_sampled,
        'ref_supported_ge1': total_ref_vis['supported_ge1'],
        'mono_verified_p4': summary['totals']['mono_funnel_all_ref_pixels']['p4_after_round_trip_2px_verified'],
        'ref_supported_but_mono_failed': summary['totals']['ref_supported_but_mono_failed_count'],
    }, indent=2))


if __name__ == '__main__':
    main()
