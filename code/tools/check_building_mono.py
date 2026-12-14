"""Read-only offline inspection of monocular alignment and cross-view verification on building scenes."""
import argparse
import contextlib
import gc
import io
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from pyhocon import ConfigFactory
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / 'code'

SCENES = [
    ('TanksAndTemples', 1, 'Church', 'church_mono.conf'),
    ('TanksAndTemples', 2, 'Barn', 'church_mono.conf'),
    ('TanksAndTemples', 3, 'Courthouse', 'church_mono.conf'),
    ('DTU', 24, 'DTU_scan24', 'dtu_building_mono.conf'),
    ('DTU', 40, 'DTU_scan40', 'dtu_building_mono.conf'),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'exp' / 'building_mono_check',
        help='Output directory for summary.json and visual previews.',
    )
    return parser.parse_args()


def dist_stats(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {'count': 0}
    return {
        'count': int(arr.size),
        'min': float(np.min(arr)),
        'p10': float(np.percentile(arr, 10)),
        'median': float(np.median(arr)),
        'mean': float(np.mean(arr)),
        'p90': float(np.percentile(arr, 90)),
        'max': float(np.max(arr)),
    }


def evaluate_mode(ds_aligned, ds_verified, raw_monos, cert_thresh=0.5):
    n_views = len(ds_aligned)
    h, w = ds_aligned.img_res
    total_px = n_views * h * w

    aligned_valid = [v.numpy().reshape(h, w) > 0.5 for v in ds_aligned.mono_valid_images]
    verified_mask = [v.numpy().reshape(h, w) > 0.5 for v in ds_verified.mono_valid_images]
    certainties = [m['certainty'].numpy().reshape(h, w) for m in ds_aligned.match_dicts]

    high_conf_px = sum(int((c >= cert_thresh).sum()) for c in certainties)
    low_conf_px = sum(int((c < cert_thresh).sum()) for c in certainties)
    aligned_valid_low_px = sum(int((av & (c < cert_thresh)).sum()) for av, c in zip(aligned_valid, certainties))
    verified_px = sum(int(vm.sum()) for vm in verified_mask)
    per_view_verified_frac = [float(vm.mean()) for vm in verified_mask]

    # Sky / far-background leak indicators
    p10_total = 0
    p10_low_cert = 0
    p10_aligned_valid = 0
    p10_verified = 0

    upper_low_total = 0
    upper_low_low_cert = 0
    upper_low_aligned_valid = 0
    upper_low_verified = 0

    yy, _ = np.mgrid[0:h, 0:w]
    upper_third = yy < (h / 3.0)

    for raw, av, vm, c in zip(raw_monos, aligned_valid, verified_mask, certainties):
        finite_raw = raw[np.isfinite(raw)]
        p10_thr = np.percentile(finite_raw, 10)
        p15_thr = np.percentile(finite_raw, 15)

        m_p10 = np.isfinite(raw) & (raw <= p10_thr)
        p10_total += int(m_p10.sum())
        p10_low_cert += int((m_p10 & (c < cert_thresh)).sum())
        p10_aligned_valid += int((m_p10 & av).sum())
        p10_verified += int((m_p10 & vm).sum())

        m_up = upper_third & np.isfinite(raw) & (raw <= p15_thr)
        upper_low_total += int(m_up.sum())
        upper_low_low_cert += int((m_up & (c < cert_thresh)).sum())
        upper_low_aligned_valid += int((m_up & av).sum())
        upper_low_verified += int((m_up & vm).sum())

    return {
        'n_views': n_views,
        'total_pixels': total_px,
        'views_aligned_ok': sum(1 for st in ds_aligned.mono_stats if st['ok']),
        'disabled_views': [idx for idx, st in enumerate(ds_aligned.mono_stats) if not st['ok']],
        'high_conf_roma_fraction_ge_0_5': float(high_conf_px / total_px),
        'low_conf_fraction_lt_0_5': float(low_conf_px / total_px),
        'low_conf_candidates_aligned': aligned_valid_low_px,
        'low_conf_candidates_fraction': float(aligned_valid_low_px / total_px),
        'verified_pixels': verified_px,
        'verified_fraction_of_all_pixels': float(verified_px / total_px),
        'verified_fraction_of_low_conf_candidates': float(verified_px / max(aligned_valid_low_px, 1)),
        'verified_fraction_of_all_low_conf_pixels': float(verified_px / max(low_conf_px, 1)),
        'per_view_verified_fraction_stats': dist_stats(per_view_verified_frac),
        'sky_far_indicator_lowest_10pct_raw_disp': {
            'total_pixels': p10_total,
            'low_cert_pixels': p10_low_cert,
            'aligned_valid_pixels': p10_aligned_valid,
            'aligned_valid_fraction': float(p10_aligned_valid / max(p10_total, 1)),
            'verified_pixels': p10_verified,
            'verified_fraction': float(p10_verified / max(p10_total, 1)),
            'verified_fraction_of_low_cert': float(p10_verified / max(p10_low_cert, 1)),
        },
        'sky_indicator_upper_third_lowest_15pct_raw_disp': {
            'total_pixels': upper_low_total,
            'low_cert_pixels': upper_low_low_cert,
            'aligned_valid_pixels': upper_low_aligned_valid,
            'aligned_valid_fraction': float(upper_low_aligned_valid / max(upper_low_total, 1)),
            'verified_pixels': upper_low_verified,
            'verified_fraction': float(upper_low_verified / max(upper_low_total, 1)),
            'verified_fraction_of_low_cert': float(upper_low_verified / max(upper_low_low_cert, 1)),
        },
    }


def render_preview_figure(entries, output_path, title):
    # entries: list of dicts with scene, view, rgb, cert, mono_depth, aligned_valid, verified
    n_rows = len(entries)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16.5, 2.55 * n_rows), layout='constrained')
    if n_rows == 1:
        axes = axes[None, :]

    for r, item in enumerate(entries):
        rgb = item['rgb']
        cert = item['cert']
        depth = item['mono_depth']
        av = item['aligned_valid']
        vm = item['verified']
        h, w = cert.shape

        # Col 1: Input RGB
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(f"{item['scene']} | View {item['view']:02d} RGB", fontsize=9.5)

        # Col 2: RoMa confidence
        roma_vis = np.zeros((h, w, 3), dtype=np.float32)
        roma_vis[..., 0] = np.where(cert >= 0.5, 0.18, 0.14)
        roma_vis[..., 1] = np.where(cert >= 0.5, 0.45, 0.16)
        roma_vis[..., 2] = np.where(cert >= 0.5, 0.85, 0.20)
        axes[r, 1].imshow(roma_vis)
        axes[r, 1].set_title(f"RoMa cert>=0.5: {(cert >= 0.5).mean():.1%}", fontsize=9.5)

        # Col 3: Aligned mono depth (Mode B)
        if av.any():
            lo, hi = np.percentile(depth[av], (2, 98))
            if hi <= lo:
                hi = lo + 1e-6
            norm_d = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
            cmap = plt.get_cmap('plasma')
            d_rgb = cmap(norm_d)[..., :3].astype(np.float32)
            d_rgb[~av] = np.array([0.15, 0.17, 0.20], dtype=np.float32)
            axes[r, 2].imshow(d_rgb)
            axes[r, 2].set_title(f"Aligned mono depth (valid {av.mean():.1%})", fontsize=9.5)
        else:
            axes[r, 2].imshow(np.full((h, w, 3), 0.15, dtype=np.float32))
            axes[r, 2].set_title("Aligned mono depth (VIEW DISABLED)", fontsize=9.5)

        # Col 4: Verified overlay on dimmed RGB
        overlay = rgb * 0.45
        weak_rej = (cert < 0.5) & ~vm
        strong = cert >= 0.5
        overlay[weak_rej] = overlay[weak_rej] * 0.8 + np.array([0.55, 0.18, 0.12]) * 0.2
        overlay[strong] = overlay[strong] * 0.75 + np.array([0.18, 0.45, 0.85]) * 0.25
        overlay[vm] = np.array([0.13, 0.82, 0.38])
        axes[r, 3].imshow(overlay.clip(0.0, 1.0))
        low_cnt = max(int((cert < 0.5).sum()), 1)
        axes[r, 3].set_title(
            f"Verified: {vm.mean():.1%} all ({int(vm.sum()) / low_cnt:.1%} of weak)",
            fontsize=9.5,
        )

    for ax in axes.flat:
        ax.set_axis_off()

    handles = [
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#22D161', markersize=8, label='Verified mono (added supervision)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#2E73D9', markersize=8, label='RoMa reliable (cert >= 0.5)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#8C2E1F', markersize=8, label='Weak match rejected (sky/occluded/biased)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#262B33', markersize=8, label='Invalid mono (t<=0 / clipped)'),
    ]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.015), ncol=4, fontsize=8.5, frameon=True)
    fig.suptitle(title, fontsize=12)
    fig.savefig(output_path, dpi=155, bbox_inches='tight')
    plt.close(fig)


def inspect_scene(family, scan_id, name, conf_name):
    from datasets import mono_align
    from datasets.scene_dataset import SceneDatasetDN

    conf = ConfigFactory.parse_file(str(CODE_DIR / 'confs' / conf_name))
    base_ds_conf = dict(conf['dataset'])
    base_ds_conf['scan_id'] = scan_id

    # Mode A: config defaults (no holdout gate, no min_depth_factor)
    mode_a_conf = {
        **base_ds_conf,
        'align_max_holdout_error': None,
        'align_min_depth_factor': 0.0,
        'mono_verify_views': False,
        'mono_plane_regions': None,
    }
    mode_a_ver_conf = {
        **mode_a_conf,
        'mono_verify_views': True,
        'mono_verify_cert_thresh': 0.5,
        'mono_verify_rel_tol': 0.05,
        'mono_verify_min_parallax_deg': 2.0,
        'mono_verify_round_trip_px': 2.0,
    }

    # Mode B: ablation-gated pipeline (matching scannet_mono_ablation.conf + verified)
    mode_b_conf = {
        **base_ds_conf,
        'align_max_holdout_error': 0.10,
        'align_min_depth_factor': 0.10,
        'mono_verify_views': False,
        'mono_plane_regions': None,
    }
    mode_b_ver_conf = {
        **mode_b_conf,
        'mono_verify_views': True,
        'mono_verify_cert_thresh': 0.5,
        'mono_verify_rel_tol': 0.05,
        'mono_verify_min_parallax_deg': 2.0,
        'mono_verify_round_trip_px': 2.0,
    }

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ds_a = SceneDatasetDN(**mode_a_conf)
        ds_a_ver = SceneDatasetDN(**mode_a_ver_conf)
        ds_b = SceneDatasetDN(**mode_b_conf)
        ds_b_ver = SceneDatasetDN(**mode_b_ver_conf)

    h, w = ds_a.img_res
    n_views = len(ds_a)
    mono_paths = sorted(Path(ds_a.instance_dir).glob(base_ds_conf['mono_depth_pattern']))
    raw_monos = [mono_align.load_mono(str(p), h, w).reshape(h, w) for p in mono_paths]
    z_tris = [
        mono_align.tri_points_to_cam_z(ds_a.match_dicts[i]['points_A'].numpy(), ds_a.pose_all[i].numpy())
        for i in range(n_views)
    ]
    certs = [ds_a.match_dicts[i]['certainty'].numpy().reshape(-1) for i in range(n_views)]

    detected_type, corr_d, corr_disp = mono_align.detect_mono_type(
        [r.reshape(-1) for r in raw_monos], z_tris, certs, base_ds_conf['align_cert_thresh']
    )

    # Also measure holdout error and shift t on every view independently
    holdout_errors = []
    holdout_covs = []
    shift_ts = []
    scale_ss = []
    gate_failures = []
    for i in range(n_views):
        st = ds_b.mono_stats[i]
        res_h = mono_align.align_mono_depth(
            raw_monos[i].reshape(-1), z_tris[i], certs[i], base_ds_conf['mono_depth_type'],
            cert_thresh=ds_a.mono_stats[i]['cert_thresh'],
            min_points=base_ds_conf['align_min_points'],
            min_depth_factor=0.10,
            holdout=0.2,
        )
        holdout_errors.append(res_h['absrel_holdout'])
        holdout_covs.append(res_h['holdout_valid_fraction'])
        shift_ts.append(ds_a.mono_stats[i]['t'])
        scale_ss.append(ds_a.mono_stats[i]['s'])
        if not st['ok']:
            gate_failures.append({
                'view': i,
                'holdout_error': st.get('absrel_holdout'),
                'holdout_coverage': st.get('holdout_valid_fraction'),
                's': st.get('s'),
                't': st.get('t'),
                'n_fit': st.get('n_fit'),
            })

    mode_a_summary = evaluate_mode(ds_a, ds_a_ver, raw_monos)
    mode_b_summary = evaluate_mode(ds_b, ds_b_ver, raw_monos)

    preview_items = []
    for v in (0, n_views // 2):
        preview_items.append({
            'scene': name,
            'view': v,
            'rgb': ds_b_ver.rgb_images[v].numpy().reshape(h, w, 3).clip(0.0, 1.0),
            'cert': ds_b_ver.match_dicts[v]['certainty'].numpy().reshape(h, w),
            'mono_depth': ds_b.mono_depth_images[v].numpy().reshape(h, w),
            'aligned_valid': ds_b.mono_valid_images[v].numpy().reshape(h, w) > 0.5,
            'verified': ds_b_ver.mono_valid_images[v].numpy().reshape(h, w) > 0.5,
        })

    scene_summary = {
        'family': family,
        'scan_id': scan_id,
        'scene': name,
        'config': conf_name,
        'image_size_hw': [h, w],
        'n_views': n_views,
        'configured_mono_type': base_ds_conf['mono_depth_type'],
        'auto_detected_mono_type': detected_type,
        'corr_m_z': float(corr_d),
        'corr_m_inv_z': float(corr_disp),
        'alignment_fit_absrel_stats': dist_stats([st['absrel_fit'] for st in ds_a.mono_stats]),
        'alignment_holdout_absrel_stats': dist_stats(holdout_errors),
        'alignment_holdout_coverage_stats': dist_stats(holdout_covs),
        'shift_t_stats': dist_stats(shift_ts),
        'n_views_shift_t_positive': sum(1 for t in shift_ts if np.isfinite(t) and t > 0),
        'n_views_shift_t_nonpositive': sum(1 for t in shift_ts if np.isfinite(t) and t <= 0),
        'mode_a_ungated_config': mode_a_summary,
        'mode_b_ablation_gated_0_10': mode_b_summary,
        'mode_b_disabled_view_details': gate_failures,
        'config_gap_vs_scannet_ablation': {
            'loss_mono_depth_weight_in_conf': float(conf['loss']['mono_depth_weight']),
            'loss_mono_weight_mode_in_conf': str(conf['loss']['mono_weight_mode']),
            'has_align_max_holdout_error': 'align_max_holdout_error' in conf['dataset'],
            'has_align_min_depth_factor': 'align_min_depth_factor' in conf['dataset'],
            'has_mono_verify_views': 'mono_verify_views' in conf['dataset'],
        },
    }

    del ds_a, ds_a_ver, ds_b, ds_b_ver
    gc.collect()
    return scene_summary, preview_items


def main():
    args = parse_args()
    out_root = args.output.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(CODE_DIR))
    os.chdir(CODE_DIR)
    torch.set_num_threads(1)

    all_summaries = []
    tnt_previews = []
    dtu_previews = []

    for family, scan_id, name, conf_name in SCENES:
        print(f'Inspecting {family} scan{scan_id} ({name})...', flush=True)
        summary, previews = inspect_scene(family, scan_id, name, conf_name)
        all_summaries.append(summary)
        if family == 'TanksAndTemples':
            tnt_previews.extend(previews)
        else:
            dtu_previews.extend(previews)

    render_preview_figure(
        tnt_previews,
        out_root / 'tnt_verified_preview.png',
        'Tanks & Temples (Outdoor Buildings): RoMa Coverage vs. Aligned Mono vs. Cross-View Verified',
    )
    render_preview_figure(
        dtu_previews,
        out_root / 'dtu_verified_preview.png',
        'DTU (Architectural Models): RoMa Coverage vs. Aligned Mono vs. Cross-View Verified',
    )

    output = {
        'scenes': all_summaries,
        'rerun_command': 'D:\\learn\\conda\\miniforge3\\envs\\sparis\\python.exe code\\tools\\check_building_mono.py',
    }
    (out_root / 'summary.json').write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Done. Wrote:', out_root)


if __name__ == '__main__':
    main()
